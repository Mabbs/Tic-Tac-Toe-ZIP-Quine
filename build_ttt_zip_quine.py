#!/usr/bin/env python3
"""
Reproduces the Noughts and Crosses (Tic-Tac-Toe) branching ZIP quine
described in https://a3kino.com/notes/zip-loop/

Key design:
- Tic-Tac-Toe DAG starting with X at position 3 (top-right).
  72 states (21 board, 48 win, 3 tie); 51 terminal states have only 1 edge (0.zip -> play.zip).
- Every state file S_s is a valid, constant-size ZIP archive containing:
    * "board.txt", "I win.txt", or "A tie.txt" (all 9 bytes; 29-byte ASCII board, method=STORED).
    * Up to 8 active child ZIPs ("1.zip".."9.zip" or "0.zip", all 5 bytes, method=DEFLATE).
      Unused slots stay in place as dead space and are omitted from the Central Directory.
- Tightly packed TINY_EXEC_TABLE inside SHARED (saves ~18 KB over uniform padding so every
  back-reference stays comfortably under the 32,768-byte DEFLATE sliding window!).
- Single shared COPY_ENGINE inside SHARED (never duplicated N times).
- All N state CRC-32 checksums solved simultaneously via GF(2) Gaussian elimination.
"""

import io
import os
import struct
import zlib
import zipfile
from functools import lru_cache

# ---------------------------------------------------------------------------
# 1. Tic-Tac-Toe State Graph
# ---------------------------------------------------------------------------

WIN_LINES = [
    (0, 1, 2), (3, 4, 5), (6, 7, 8),
    (0, 3, 6), (1, 4, 7), (2, 5, 8),
    (0, 4, 8), (2, 4, 6),
]

def winner(board):
    for a, b, c in WIN_LINES:
        if board[a] != '.' and board[a] == board[b] == board[c]:
            return board[a]
    return None

def is_full(board):
    return '.' not in board

@lru_cache(None)
def minimax(board, turn):
    w = winner(board)
    if w == 'X': return (1, None)
    if w == 'O': return (-1, None)
    if is_full(board): return (0, None)
    moves = [i for i, c in enumerate(board) if c == '.']
    if turn == 'X':
        best = (-2, None)
        for m in moves:
            sc, _ = minimax(board[:m] + 'X' + board[m+1:], 'O')
            if sc > best[0]: best = (sc, m)
        return best
    else:
        best = (2, None)
        for m in moves:
            sc, _ = minimax(board[:m] + 'O' + board[m+1:], 'X')
            if sc < best[0]: best = (sc, m)
        return best

@lru_cache(None)
def best_x_move(board):
    moves = [i for i, c in enumerate(board) if c == '.']
    for m in moves:
        if winner(board[:m] + 'X' + board[m+1:]) == 'X':
            return m
    best_sc, best_m = -2, moves[0]
    for m in moves:
        sc, _ = minimax(board[:m] + 'X' + board[m+1:], 'O')
        if sc > best_sc:
            best_sc, best_m = sc, m
    return best_m

def format_board(b):
    cells = [str(i + 1) if b[i] == '.' else b[i] for i in range(9)]
    raw = f"{cells[0]} | {cells[1]} | {cells[2]}\n{cells[3]} | {cells[4]} | {cells[5]}\n{cells[6]} | {cells[7]} | {cells[8]}".encode('ascii')
    assert len(raw) == 29
    return raw

def build_graph():
    start_board = '..X......'
    states = {}
    order = []
    def add_state(board):
        if board in states: return states[board]
        idx = len(order)
        states[board] = idx
        order.append(board)
        return idx
    add_state(start_board)
    edges, status = {}, {}
    i = 0
    while i < len(order):
        b = order[i]
        if winner(b) == 'X':
            status[i] = 'win'; edges[i] = [(0, 0)]
        elif is_full(b):
            status[i] = 'tie'; edges[i] = [(0, 0)]
        else:
            status[i] = 'board'
            e = []
            for m in range(9):
                if b[m] != '.': continue
                nb = b[:m] + 'O' + b[m+1:]
                assert winner(nb) != 'O'
                if not is_full(nb):
                    xm = best_x_move(nb)
                    nb = nb[:xm] + 'X' + nb[xm+1:]
                e.append((m + 1, add_state(nb)))
            edges[i] = e
        i += 1
    return order, status, edges

# ---------------------------------------------------------------------------
# 2. DEFLATE Fixed-Huffman Encoder
# ---------------------------------------------------------------------------

LENGTH_TABLE = [
    (257, 3, 0), (258, 4, 0), (259, 5, 0), (260, 6, 0),
    (261, 7, 0), (262, 8, 0), (263, 9, 0), (264, 10, 0),
    (265, 11, 1), (266, 13, 1), (267, 15, 1), (268, 17, 1),
    (269, 19, 2), (270, 23, 2), (271, 27, 2), (272, 31, 2),
    (273, 35, 3), (274, 43, 3), (275, 51, 3), (276, 59, 3),
    (277, 67, 4), (278, 83, 4), (279, 99, 4), (280, 115, 4),
    (281, 131, 5), (282, 163, 5), (283, 195, 5), (284, 227, 5),
    (285, 258, 0),
]

DIST_TABLE = [
    (0, 1, 0), (1, 2, 0), (2, 3, 0), (3, 4, 0),
    (4, 5, 1), (5, 7, 1), (6, 9, 2), (7, 13, 2),
    (8, 17, 3), (9, 25, 3), (10, 33, 4), (11, 49, 4),
    (12, 65, 5), (13, 97, 5), (14, 129, 6), (15, 193, 6),
    (16, 257, 7), (17, 385, 7), (18, 513, 8), (19, 769, 8),
    (20, 1025, 9), (21, 1537, 9), (22, 2049, 10), (23, 3073, 10),
    (24, 4097, 11), (25, 6145, 11), (26, 8193, 12), (27, 12289, 12),
    (28, 16385, 13), (29, 24577, 13),
]

def bit_rev(val, nbits):
    r = 0
    for _ in range(nbits):
        r = (r << 1) | (val & 1)
        val >>= 1
    return r

class BitWriter:
    def __init__(self):
        self.bits = 0
        self.nbits = 0
        self.out = bytearray()

    def write(self, val, count):
        self.bits |= (val & ((1 << count) - 1)) << self.nbits
        self.nbits += count
        while self.nbits >= 8:
            self.out.append(self.bits & 0xFF)
            self.bits >>= 8
            self.nbits -= 8

    def write_huff(self, code_msb, count):
        self.write(bit_rev(code_msb, count), count)

    def write_lit(self, b):
        if b <= 143: self.write_huff(0x30 + b, 8)
        else:        self.write_huff(0x190 + (b - 144), 9)

    def write_len_sym(self, sym):
        if sym <= 279: self.write_huff(sym - 256, 7)
        else:          self.write_huff(0xC0 + (sym - 280), 8)

    def write_copy_one(self, dist, length):
        assert 1 <= dist <= 32768, f"Distance out of range: {dist}"
        assert 3 <= length <= 258, f"Length out of range: {length}"
        for i, (sym, base, extra) in enumerate(LENGTH_TABLE):
            if i == len(LENGTH_TABLE) - 1 or LENGTH_TABLE[i+1][1] > length:
                self.write_len_sym(sym)
                if extra: self.write(length - base, extra)
                break
        for i, (sym, base, extra) in enumerate(DIST_TABLE):
            if i == len(DIST_TABLE) - 1 or DIST_TABLE[i+1][1] > dist:
                self.write_huff(sym, 5)
                if extra: self.write(dist - base, extra)
                break

    def write_copy(self, dist, length):
        while length > 258:
            chunk = 258
            if length - chunk in (1, 2):
                chunk = 255
            self.write_copy_one(dist, chunk)
            length -= chunk
        assert length >= 3, f"Leftover length {length}"
        self.write_copy_one(dist, length)

    def finish_bytes(self):
        if self.nbits > 0:
            self.out.append(self.bits & 0xFF)
            self.bits = 0
            self.nbits = 0
        return bytes(self.out)

def stored_block_header(length, bfinal=0):
    return struct.pack('<BHH', 1 if bfinal else 0, length, length ^ 0xFFFF)

def encode_fixed_ops(ops, bfinal=1):
    bw = BitWriter()
    bw.write(1 if bfinal else 0, 1)
    bw.write(1, 2)
    for op in ops:
        if op[0] == 'lit':
            for b in op[1]: bw.write_lit(b)
        elif op[0] == 'copy_dist':
            bw.write_copy(op[1], op[2])
        else:
            raise ValueError(op)
    bw.write_len_sym(256)
    return bw.finish_bytes()

def encode_te_mod5(ops, target_mod5):
    """
    Encode TINY_EXEC ops (BFINAL=0 fixed Huffman) + byte-aligning empty stored block
    (`00 00 ff ff`), ensuring len(result) % 5 == target_mod5.
    Uses empty fixed-Huffman blocks (10 bits) and, if needed, splits the first copy
    with length >= 6 into two copies (3 + (length-3)) to hit all 5 residues mod 5.
    """
    variants = [ops]
    for i, op in enumerate(ops):
        if op[0] == 'copy_dist' and op[2] >= 6:
            v = list(ops)
            v[i:i+1] = [('copy_dist', op[1], 3), ('copy_dist', op[1], op[2] - 3)]
            variants.append(v)
            break
    for v_ops in variants:
        for n_fix in range(8):
            bw = BitWriter()
            bw.write(0, 1)
            bw.write(1, 2)
            for op in v_ops:
                if op[0] == 'lit':
                    for b in op[1]: bw.write_lit(b)
                else:
                    bw.write_copy(op[1], op[2])
            bw.write_len_sym(256)
            for _ in range(n_fix):
                bw.write(0, 1)
                bw.write(1, 2)
                bw.write_len_sym(256)
            bw.write(0, 1)
            bw.write(0, 2)
            raw = bytearray(bw.finish_bytes())
            raw.extend(b'\x00\x00\xff\xff')
            if len(raw) % 5 == target_mod5:
                return bytes(raw)
    raise RuntimeError("Could not align TINY_EXEC mod 5!")

# ---------------------------------------------------------------------------
# 3. Main Builder
# ---------------------------------------------------------------------------

TEXT_LEN = 29
TEXT_NAMES = {
    'board': b'board.txt',
    'win':   b'I win.txt',
    'tie':   b'A tie.txt',
}
MAX_K = 8
MAX_CD_SIZE = 55 + MAX_K * 51   # 463 bytes
TAIL_LEN = MAX_CD_SIZE + 22     # 485 bytes
EMPTY_BLK = b'\x00\x00\x00\xff\xff'

def build_and_verify():
    order, status, edges = build_graph()
    N = len(order)
    print(f"Building Tic-Tac-Toe ZIP quine for N={N} states (packed TINY_EXEC_TABLE)...")

    state_text_name = [TEXT_NAMES[status[s]] for s in range(N)]
    state_text_body = [format_board(order[s]) for s in range(N)]
    state_text_crc = [zlib.crc32(state_text_body[s]) & 0xFFFFFFFF for s in range(N)]

    def compile_layout(slot_te_len, copy_engine_len, te_lens_guess, crc_vec=None):
        if crc_vec is None:
            crc_vec = [0] * N
        assert slot_te_len % 5 == 0, "Keep slot_te_len divisible by 5 for clean mod-5 alignment"

        # Tightly packed TINY_EXEC offsets inside TINY_EXEC_TABLE
        te_offs = []
        cur = 0
        for s in range(N):
            te_offs.append(cur)
            cur += te_lens_guess[s]
        et_total = cur

        slot_desc_size = 4 + 5 + 39 + slot_te_len
        patch_text_off = 0
        patch_tail_off = TEXT_LEN
        patch_slots_off = patch_tail_off + TAIL_LEN
        patch_len = patch_slots_off + MAX_K * slot_desc_size

        tpl_keys = [
            'lfh0_pre', 'lfh0_mid',
            'clfh_pre', 'clfh_mid', 'zip_ext',
            'tcd_pre', 'tcd_mid',
            'ccd_pre', 'ccd_mid',
            'eocd_pre', 'slot_offs',
            'ex_hdr_0', 'ex_hdr_p',
            'z_hdr_39', 'z_hdr_sh',
            'empty_blk',
        ]
        def make_templates(z_len, shared_len, cd_off, file_len=0):
            ex0_len = 4 + shared_len + patch_len
            exp_len = 4 + patch_len
            base_after_text = 39 + ex0_len + TEXT_LEN
            slot_step = 35 + exp_len + z_len
            t_slot_offs = b''.join(
                struct.pack('<I', base_after_text + k * slot_step)
                for k in range(MAX_K)
            )
            return {
                'lfh0_pre': struct.pack('<4sHHHHHIIIHH', b'PK\x03\x04', 20, 0, 0, 0, 0x5421, 0, TEXT_LEN, TEXT_LEN, 9, ex0_len)[:14],
                'lfh0_mid': struct.pack('<4sHHHHHIIIHH', b'PK\x03\x04', 20, 0, 0, 0, 0x5421, 0, TEXT_LEN, TEXT_LEN, 9, ex0_len)[18:30],
                'clfh_pre': struct.pack('<4sHHHHHIIIHH', b'PK\x03\x04', 20, 0, 8, 0, 0x5421, 0, z_len, file_len, 5, exp_len)[:14],
                'clfh_mid': struct.pack('<4sHHHHHIIIHH', b'PK\x03\x04', 20, 0, 8, 0, 0x5421, 0, z_len, file_len, 5, exp_len)[18:30],
                'zip_ext':  b'.zip',
                'tcd_pre':  struct.pack('<4sHHHHHHIIIHHHHHII', b'PK\x01\x02', 20, 20, 0, 0, 0, 0x5421, 0, TEXT_LEN, TEXT_LEN, 9, 0, 0, 0, 0, 0, 0)[:16],
                'tcd_mid':  struct.pack('<4sHHHHHHIIIHHHHHII', b'PK\x01\x02', 20, 20, 0, 0, 0, 0x5421, 0, TEXT_LEN, TEXT_LEN, 9, 0, 0, 0, 0, 0, 0)[20:46],
                'ccd_pre':  struct.pack('<4sHHHHHHIIIHHHHHII', b'PK\x01\x02', 20, 20, 0, 8, 0, 0x5421, 0, z_len, file_len, 5, 0, 0, 0, 0, 0, 0)[:16],
                'ccd_mid':  struct.pack('<4sHHHHHHIIIHHHHHII', b'PK\x01\x02', 20, 20, 0, 8, 0, 0x5421, 0, z_len, file_len, 5, 0, 0, 0, 0, 0, 0)[20:42],
                'eocd_pre': b'PK\x05\x06\x00\x00\x00\x00',
                'slot_offs': t_slot_offs,
                'ex_hdr_0': struct.pack('<HH', 0x9999, shared_len + patch_len),
                'ex_hdr_p': struct.pack('<HH', 0x9998, patch_len),
                'z_hdr_39': stored_block_header(39, bfinal=0),
                'z_hdr_sh': stored_block_header(4 + shared_len, bfinal=0),
                'empty_blk': EMPTY_BLK,
            }

        dummy_tpl = make_templates(0, 0, 0)
        tpl_offsets = {}
        tpl_len = 0
        for k in tpl_keys:
            tpl_offsets[k] = tpl_len
            tpl_len += len(dummy_tpl[k])

        sd_entry_size = 46
        ce_base = 0
        tpl_base = copy_engine_len
        for k in tpl_keys:
            tpl_offsets[k] += tpl_base
        sd_base = tpl_base + tpl_len
        et_base = sd_base + N * sd_entry_size
        shared_len = et_base + et_total

        ex0_len = 4 + shared_len + patch_len
        exp_len = 4 + patch_len
        z_len = (5 + 39) + (5 + 4 + shared_len) + slot_te_len + copy_engine_len
        slot_step = 35 + exp_len + z_len
        cd_off = 39 + ex0_len + TEXT_LEN + MAX_K * slot_step
        file_len = cd_off + TAIL_LEN

        tpl = make_templates(z_len, shared_len, cd_off, file_len)

        # Build TINY_EXEC[s] (packed tightly, each aligned mod 5 to 0)
        tiny_exec_raws = []
        new_te_lens = []
        for s in range(N):
            ops = []
            shared_base = 43
            cur_pos = 43 + shared_len

            def emit_sh(off, length):
                nonlocal cur_pos
                dist = cur_pos - (shared_base + off)
                assert 1 <= dist <= 32768, f"TINY_EXEC s={s} dist={dist}"
                ops.append(('copy_dist', dist, length))
                cur_pos += length

            def emit_lit(b):
                nonlocal cur_pos
                ops.append(('lit', b))
                cur_pos += len(b)

            def emit_sd(st, off, length):
                emit_sh(sd_base + st * sd_entry_size + off, length)

            # 1) text_body[s]
            emit_sd(s, 17, TEXT_LEN)

            # 2) tail[s]
            es = edges[s]
            emit_sh(tpl_offsets['tcd_pre'], 16)
            emit_sd(s, 4, 4)
            emit_sh(tpl_offsets['tcd_mid'], 26)
            emit_sd(s, 8, 9)
            for k, (digit, nxt) in enumerate(es):
                emit_sh(tpl_offsets['ccd_pre'], 16)
                emit_sd(nxt, 0, 4)
                emit_sh(tpl_offsets['ccd_mid'], 22)
                emit_sh(tpl_offsets['slot_offs'] + k * 4, 4)
                emit_lit(bytes([ord('0') + digit]))
                emit_sh(tpl_offsets['zip_ext'], 4)
            num_entries = 1 + len(es)
            cd_size = 55 + len(es) * 51
            comment_len = MAX_CD_SIZE - cd_size
            emit_sh(tpl_offsets['eocd_pre'], 8)
            emit_lit(struct.pack('<HHIIH', num_entries, num_entries, cd_size, cd_off, comment_len))
            if comment_len > 0:
                emit_sh(tpl_offsets['eocd_pre'] + 4, 4)
                rem = comment_len - 4
                while rem >= 3:
                    c = min(rem, 258)
                    if rem - c in (1, 2): c -= 3
                    ops.append(('copy_dist', 4, c))
                    cur_pos += c
                    rem -= c
                if rem > 0:
                    emit_lit(b'\x00' * rem)

            # 3) 8 child slot descriptors (with overlap-copy for repeated unused (0,0) slots!)
            emitted_zero_slot_pos = None
            for k in range(MAX_K):
                if k < len(es):
                    digit, nxt = es[k]
                    is_zero = (digit == 0 and nxt == 0)
                else:
                    digit, nxt = 0, 0
                    is_zero = True
                if is_zero and emitted_zero_slot_pos is not None:
                    # Copy the already-emitted (0, 0) slot_desc directly!
                    dist_z = cur_pos - emitted_zero_slot_pos
                    rem = slot_desc_size
                    while rem >= 3:
                        c = min(rem, 258)
                        if rem - c in (1, 2): c -= 3
                        ops.append(('copy_dist', dist_z, c))
                        cur_pos += c
                        rem -= c
                    assert rem == 0
                    continue
                if is_zero:
                    emitted_zero_slot_pos = cur_pos
                emit_sd(nxt, 0, 4)
                emit_lit(bytes([ord('0') + digit]) + b'.zip')
                emit_sh(tpl_offsets['lfh0_pre'], 14)
                emit_sd(nxt, 4, 4)
                emit_sh(tpl_offsets['lfh0_mid'], 12)
                emit_sd(nxt, 8, 9)
                # Copy packed tiny_exec[nxt] (length is multiple of 5!)
                t_len = te_lens_guess[nxt]
                emit_sh(et_base + te_offs[nxt], t_len)
                pad_bytes = slot_te_len - t_len
                if pad_bytes > 0:
                    assert pad_bytes % 5 == 0
                    emit_sh(tpl_offsets['empty_blk'], 5)
                    rem = pad_bytes - 5
                    while rem >= 3:
                        c = min(rem, 258)
                        if rem - c in (1, 2): c -= 3
                        ops.append(('copy_dist', 5, c))
                        cur_pos += c
                        rem -= c
                    assert rem == 0

            assert cur_pos == 43 + shared_len + patch_len
            raw = encode_te_mod5(ops, 0)
            tiny_exec_raws.append(raw)
            new_te_lens.append(len(raw))

        # Build COPY_ENGINE (100% identical for all states!)
        ce_ops = []
        shared_base = 43
        patch_base = 43 + shared_len
        cur_pos = 43 + shared_len + patch_len

        def ce_sh(off, length):
            nonlocal cur_pos
            dist = cur_pos - (shared_base + off)
            assert 1 <= dist <= 32768, f"CE sh dist={dist} (cur={cur_pos}, sh_base={shared_base}, off={off}, sh_len={shared_len}, z_len={z_len}, patch_len={patch_len})"
            ce_ops.append(('copy_dist', dist, length))
            cur_pos += length

        def ce_pa(off, length):
            nonlocal cur_pos
            dist = cur_pos - (patch_base + off)
            assert 1 <= dist <= 32768, f"CE pa dist={dist} (cur={cur_pos}, pa_base={patch_base}, off={off}, z_len={z_len}, patch_len={patch_len})"
            ce_ops.append(('copy_dist', dist, length))
            cur_pos += length

        ce_pa(patch_text_off, TEXT_LEN)
        for k in range(MAX_K):
            sd_off = patch_slots_off + k * slot_desc_size
            ce_sh(tpl_offsets['clfh_pre'], 14)
            ce_pa(sd_off + 0, 4)
            ce_sh(tpl_offsets['clfh_mid'], 12)
            ce_pa(sd_off + 4, 5)
            ce_sh(tpl_offsets['ex_hdr_p'], 4)
            new_patch_base = cur_pos
            ce_pa(0, patch_len)
            patch_base = new_patch_base

            ce_sh(tpl_offsets['z_hdr_39'], 5)
            ce_pa(sd_off + 9, 39)
            ce_sh(tpl_offsets['z_hdr_sh'], 5)
            ce_sh(tpl_offsets['ex_hdr_0'], 4)
            new_shared_base = cur_pos
            ce_sh(0, shared_len)
            shared_base = new_shared_base
            ce_pa(sd_off + 48, slot_te_len)
            ce_sh(ce_base, copy_engine_len)

        ce_pa(patch_tail_off, TAIL_LEN)
        assert cur_pos == file_len
        ce_raw = encode_fixed_ops(ce_ops, bfinal=1)
        max_te = max(new_te_lens)
        max_ce = len(ce_raw)

        if new_te_lens != te_lens_guess or max_te > slot_te_len or max_ce > copy_engine_len:
            next_slot = max(slot_te_len, ((max_te + 4) // 5) * 5)
            next_ce = max(copy_engine_len, max_ce)
            return None, next_slot, next_ce, new_te_lens, shared_len, patch_len, z_len, file_len

        padded_ce = ce_raw + b'\x00' * (copy_engine_len - len(ce_raw))

        # Assemble SHARED
        shared = bytearray()
        shared.extend(padded_ce)
        for k in tpl_keys:
            shared.extend(tpl[k])
        crc_offsets_in_shared = []
        for s in range(N):
            crc_offsets_in_shared.append(len(shared))
            shared.extend(struct.pack('<II', crc_vec[s], state_text_crc[s]))
            shared.extend(state_text_name[s])
            shared.extend(state_text_body[s])
        for b in tiny_exec_raws:
            shared.extend(b)
        assert len(shared) == shared_len

        padded_tes_for_patch = [
            tiny_exec_raws[s] + EMPTY_BLK * ((slot_te_len - len(tiny_exec_raws[s])) // 5)
            for s in range(N)
        ]

        return {
            'tpl': tpl,
            'shared': bytes(shared),
            'padded_tes_for_patch': padded_tes_for_patch,
            'padded_ce': padded_ce,
            'crc_offsets_in_shared': crc_offsets_in_shared,
            'z_len': z_len,
            'cd_off': cd_off,
            'file_len': file_len,
            'shared_len': shared_len,
            'patch_len': patch_len,
            'slot_te_len': slot_te_len,
            'copy_engine_len': copy_engine_len,
            'slot_desc_size': slot_desc_size,
            'max_te': max_te,
            'max_ce': max_ce,
            'ex0_len': ex0_len,
            'exp_len': exp_len,
            'slot_step': slot_step,
            'et_total': et_total,
        }, slot_te_len, copy_engine_len, new_te_lens, shared_len, patch_len, z_len, file_len

    # Fixed-point convergence
    slot_te_len = 400
    ce_len = 3000
    te_lens_guess = [150] * N
    for it in range(12):
        out = compile_layout(slot_te_len, ce_len, te_lens_guess)
        res, ns, nce, ntl, sh_len, pa_len, z_len, f_len = out
        print(f"  iter {it}: slot_te={slot_te_len} (max={max(ntl)}), et_total={sum(ntl)}, ce={ce_len} (max={nce}), sh={sh_len}, pa={pa_len}, z={z_len}, file={f_len}")
        if res is not None:
            break
        slot_te_len, ce_len, te_lens_guess = ns, nce, ntl
    else:
        raise RuntimeError("Did not converge!")

    def build_patch(s, crc_vec):
        p = bytearray()
        p.extend(state_text_body[s])
        es = edges[s]
        tpl = res['tpl']
        p.extend(tpl['tcd_pre'])
        p.extend(struct.pack('<I', state_text_crc[s]))
        p.extend(tpl['tcd_mid'])
        p.extend(state_text_name[s])
        for k, (digit, nxt) in enumerate(es):
            p.extend(tpl['ccd_pre'])
            p.extend(struct.pack('<I', crc_vec[nxt]))
            p.extend(tpl['ccd_mid'])
            p.extend(tpl['slot_offs'][k*4:(k+1)*4])
            p.extend(bytes([ord('0') + digit]))
            p.extend(tpl['zip_ext'])
        num_entries = 1 + len(es)
        cd_size = 55 + len(es) * 51
        comment_len = MAX_CD_SIZE - cd_size
        p.extend(tpl['eocd_pre'])
        p.extend(struct.pack('<HHIIH', num_entries, num_entries, cd_size, res['cd_off'], comment_len))
        p.extend(b'\x00' * comment_len)
        for k in range(MAX_K):
            if k < len(es): digit, nxt = es[k]
            else:           digit, nxt = 0, 0
            p.extend(struct.pack('<I', crc_vec[nxt]))
            p.extend(bytes([ord('0') + digit]) + b'.zip')
            p.extend(tpl['lfh0_pre'])
            p.extend(struct.pack('<I', state_text_crc[nxt]))
            p.extend(tpl['lfh0_mid'])
            p.extend(state_text_name[nxt])
            p.extend(res['padded_tes_for_patch'][nxt])
        assert len(p) == res['patch_len']
        return bytes(p)

    def build_all_files(crc_vec):
        sh = bytearray(res['shared'])
        for t in range(N):
            struct.pack_into('<I', sh, res['crc_offsets_in_shared'][t], crc_vec[t])
        sh_bytes = bytes(sh)
        tpl = res['tpl']
        patches = [build_patch(s, crc_vec) for s in range(N)]
        files = []
        for s in range(N):
            f = bytearray()
            f.extend(tpl['lfh0_pre'])
            f.extend(struct.pack('<I', state_text_crc[s]))
            f.extend(tpl['lfh0_mid'])
            f.extend(state_text_name[s])
            f.extend(tpl['ex_hdr_0'])
            f.extend(sh_bytes)
            f.extend(patches[s])
            f.extend(state_text_body[s])
            es = edges[s]
            for k in range(MAX_K):
                if k < len(es): digit, nxt = es[k]
                else:           digit, nxt = 0, 0
                f.extend(tpl['clfh_pre'])
                f.extend(struct.pack('<I', crc_vec[nxt]))
                f.extend(tpl['clfh_mid'])
                f.extend(bytes([ord('0') + digit]) + b'.zip')
                f.extend(tpl['ex_hdr_p'])
                f.extend(patches[s])
                f.extend(tpl['z_hdr_39'])
                f.extend(tpl['lfh0_pre'])
                f.extend(struct.pack('<I', state_text_crc[nxt]))
                f.extend(tpl['lfh0_mid'])
                f.extend(state_text_name[nxt])
                f.extend(tpl['z_hdr_sh'])
                f.extend(tpl['ex_hdr_0'])
                f.extend(sh_bytes)
                f.extend(res['padded_tes_for_patch'][nxt])
                f.extend(res['padded_ce'])
            f.extend(patches[s][TEXT_LEN:TEXT_LEN + TAIL_LEN])
            assert len(f) == res['file_len']
            files.append(bytes(f))
        return files

    # 1) Verify DEFLATE byte-for-byte decompression BEFORE solving CRC-32!
    print("Sanity-checking DEFLATE decompression for all edges (crc=0)...")
    dummy_files = build_all_files([0] * N)
    z_base_0 = 39 + res['ex0_len'] + TEXT_LEN + 35 + res['exp_len']
    for s in range(N):
        for k, (digit, nxt) in enumerate(edges[s]):
            off = z_base_0 + k * res['slot_step']
            zdata = dummy_files[s][off:off + res['z_len']]
            out = zlib.decompress(zdata, -15)
            if out != dummy_files[nxt]:
                for p in range(min(len(out), len(dummy_files[nxt]))):
                    if out[p] != dummy_files[nxt][p]:
                        raise AssertionError(
                            f"Mismatch s={s}, k={k} (digit={digit}, nxt={nxt}): "
                            f"pos={p}/{len(dummy_files[nxt])} got={out[p:p+16].hex()} exp={dummy_files[nxt][p:p+16].hex()}"
                        )
                raise AssertionError(f"Len mismatch s={s}, k={k}: got {len(out)} exp {len(dummy_files[nxt])}")
    print("SUCCESS: ALL edges decompress BYTE-FOR-BYTE identically!")

    # 2) Solve 32N x 32N CRC-32 linear system over GF(2)
    print(f"Solving {32*N} x {32*N} CRC-32 linear system over GF(2)...")
    POLY = 0xEDB88320
    file_len = res['file_len']
    sh_len = res['shared_len']

    def mat_mul(A, B):
        out = [0] * 32
        for i in range(32):
            v, r = A[i], 0
            while v:
                lsb = v & -v
                r ^= B[lsb.bit_length() - 1]
                v ^= lsb
            out[i] = r
        return out

    def apply_mat(M, vec):
        r = 0
        while vec:
            lsb = vec & -vec
            r ^= M[lsb.bit_length() - 1]
            vec ^= lsb
        return r

    pow2_mats = []
    m0 = []
    for bit in range(32):
        c = 1 << bit
        for _ in range(8):
            c = (c >> 1) ^ POLY if (c & 1) else (c >> 1)
        m0.append(c)
    pow2_mats.append(m0)
    for _ in range(20):
        pow2_mats.append(mat_mul(pow2_mats[-1], pow2_mats[-1]))

    def shift_crc_state(state_32, n_bytes):
        bit = 0
        while n_bytes:
            if n_bytes & 1:
                state_32 = apply_mat(pow2_mats[bit], state_32)
            n_bytes >>= 1
            bit += 1
        return state_32

    def uint32_at_pos_matrix(pos):
        n0 = file_len - pos
        return [shift_crc_state(1 << (b % 8), n0 - (b // 8)) for b in range(32)]

    def patch_crc_occs(s):
        out_o = []
        es = edges[s]
        for k, (_, nxt) in enumerate(es):
            out_o.append((nxt, TEXT_LEN + 55 + k * 51 + 16))
        for k in range(MAX_K):
            nxt = es[k][1] if k < len(es) else 0
            out_o.append((nxt, TEXT_LEN + TAIL_LEN + k * res['slot_desc_size'] + 0))
        return out_o

    def get_all_crc_occurrences(s):
        occs = []
        es = edges[s]
        p_occs = patch_crc_occs(s)
        for t in range(N):
            occs.append((t, 43 + res['crc_offsets_in_shared'][t]))
        for t, po in p_occs:
            occs.append((t, 43 + sh_len + po))
        base_slots = 39 + res['ex0_len'] + TEXT_LEN
        for k in range(MAX_K):
            nxt = es[k][1] if k < len(es) else 0
            slot_off = base_slots + k * res['slot_step']
            occs.append((nxt, slot_off + 14))
            pa_off = slot_off + 35 + 4
            for t, po in p_occs:
                occs.append((t, pa_off + po))
            z_sh_off = slot_off + 35 + res['exp_len'] + 44 + 9
            for t in range(N):
                occs.append((t, z_sh_off + res['crc_offsets_in_shared'][t]))
        for k, (_, nxt) in enumerate(es):
            occs.append((nxt, res['cd_off'] + 55 + k * 51 + 16))
        return occs

    num_vars = 32 * N
    c0_vec = 0
    M_rows = [0] * num_vars
    for s in range(N):
        c0_vec |= (zlib.crc32(dummy_files[s]) & 0xFFFFFFFF) << (32 * s)
        t_mats = {}
        for t, pos in get_all_crc_occurrences(s):
            mp = uint32_at_pos_matrix(pos)
            if t not in t_mats:
                t_mats[t] = mp
            else:
                cur = t_mats[t]
                for b in range(32):
                    cur[b] ^= mp[b]
        s_base = 32 * s
        for t, cols in t_mats.items():
            t_base = 32 * t
            for b in range(32):
                col_idx = t_base + b
                col_val = cols[b]
                while col_val:
                    lsb = col_val & -col_val
                    M_rows[s_base + lsb.bit_length() - 1] |= 1 << col_idx
                    col_val ^= lsb

    A_rows = [M_rows[r] ^ (1 << r) for r in range(num_vars)]
    rhs = c0_vec

    for col in range(num_vars):
        col_mask = 1 << col
        pivot = -1
        for r in range(col, num_vars):
            if A_rows[r] & col_mask:
                pivot = r
                break
        if pivot == -1:
            raise RuntimeError(f"Singular matrix at col {col}!")
        if pivot != col:
            A_rows[col], A_rows[pivot] = A_rows[pivot], A_rows[col]
            if ((rhs >> col) & 1) != ((rhs >> pivot) & 1):
                rhs ^= (1 << col) | (1 << pivot)
        p_row = A_rows[col]
        p_bit = (rhs >> col) & 1
        for r in range(num_vars):
            if r != col and (A_rows[r] & col_mask):
                A_rows[r] ^= p_row
                if p_bit:
                    rhs ^= 1 << r

    solved_crc = [(rhs >> (32 * s)) & 0xFFFFFFFF for s in range(N)]
    final_files = build_all_files(solved_crc)

    # 3) Full verification of ALL 72 files!
    for s in range(N):
        actual = zlib.crc32(final_files[s]) & 0xFFFFFFFF
        assert actual == solved_crc[s], f"State {s} CRC mismatch!"

    for s in range(N):
        zf = zipfile.ZipFile(io.BytesIO(final_files[s]), 'r')
        bad = zf.testzip()
        assert bad is None, f"State {s} testzip failed on {bad}"
        names = zf.namelist()
        exp_names = [state_text_name[s].decode('ascii')] + [f"{d}.zip" for d, _ in edges[s]]
        assert names == exp_names, f"State {s} names mismatch"
        assert zf.read(exp_names[0]) == state_text_body[s]
        for d, nxt in edges[s]:
            assert zf.read(f"{d}.zip") == final_files[nxt], f"State {s} -> {d}.zip mismatch"

    print(f"VERIFIED: All {N} ZIP files pass CRC-32, zipfile.testzip(), text check, AND exact byte-for-byte child extraction!")

    out_dir = "/working_dir/c_0c0d7bb1b8aea1fd/artifacts/file_generation/ttl=63d/output"
    os.makedirs(out_dir, exist_ok=True)
    play_path = os.path.join(out_dir, "play.zip")
    with open(play_path, 'wb') as f:
        f.write(final_files[0])

    # Stats
    board_cnt = sum(1 for s in status.values() if s == 'board')
    win_cnt = sum(1 for s in status.values() if s == 'win')
    tie_cnt = sum(1 for s in status.values() if s == 'tie')
    indeg = {i: 0 for i in range(N)}
    for i, es in edges.items():
        for _, nxt in es:
            indeg[nxt] += 1
    shared_cnt = sum(1 for d in indeg.values() if d > 1)

    @lru_cache(None)
    def count_games(idx):
        if status[idx] == 'win': return (1, 0)
        if status[idx] == 'tie': return (0, 1)
        w = t = 0
        for _, nxt in edges[idx]:
            dw, dt = count_games(nxt)
            w += dw; t += dt
        return (w, t)
    gw, gt = count_games(0)

    print("\n=== SUMMARY ===")
    print(f"Output: {play_path}")
    print(f"File size: {len(final_files[0]):,} bytes")
    print(f"CRC-32 of play.zip: {solved_crc[0]:08x}")
    print(f"Total states: {N} (board={board_cnt}, win={win_cnt}, tie={tie_cnt})")
    print(f"Shared states (in-degree > 1): {shared_cnt}")
    print(f"Total game paths: {gw + gt} (X wins={gw}, ties={gt})")
    print(f"Window metrics: shared={res['shared_len']}, et_total={res['et_total']}, slot_te={res['slot_te_len']} (max={res['max_te']}), ce={res['copy_engine_len']} (max={res['max_ce']}), patch={res['patch_len']}, z_len={res['z_len']} (<32,768)")

if __name__ == '__main__':
    build_and_verify()