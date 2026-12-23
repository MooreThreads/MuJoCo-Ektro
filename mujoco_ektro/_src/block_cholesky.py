# Copyright 2025 The Newton Developers
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ==============================================================================

# Modifications Copyright (c) 2026 Moore Threads Technology Co., Ltd ("Moore Threads").
# Modifications are licensed under the Apache License, Version 2.0.

from __future__ import annotations

from functools import lru_cache

import ektro as ek


def _validate_block_cholesky_static_args(block_size: int, matrix_size_static: int):
    if block_size <= 0:
        raise ValueError(f"block_size must be positive, got {block_size}")
    if matrix_size_static <= 0:
        raise ValueError(f"matrix_size_static must be positive, got {matrix_size_static}")
    if matrix_size_static % block_size != 0:
        raise ValueError(
            "matrix_size_static must be a multiple of block_size for blocked Cholesky; "
            f"got block_size={block_size}, matrix_size_static={matrix_size_static}"
        )


@lru_cache(maxsize=None)
def create_blocked_cholesky_factorize_solve_func(block_size: int, matrix_size_static: int):
    """Create a blocked upper-Cholesky factorization and solve."""

    _validate_block_cholesky_static_args(block_size, matrix_size_static)
    BLOCK_SIZE = ek.static(int(block_size))

    @ek.func
    def blocked_cholesky_factorize_solve_func(
        h_in: ek.array2d[ek.float32],
        grad_in: ek.array[ek.float32],
        matrix_size: int,
        hfactor_out: ek.array2d[ek.float32],
        mgrad_out: ek.array[ek.float32],
    ):
        block_count = matrix_size // block_size
        for k_block in range(block_count):
            k = k_block * block_size
            end = k + block_size

            a_kk = ek.tile.load(
                h_in,
                shape=(BLOCK_SIZE, BLOCK_SIZE),
                offset=(k, k),
                bounds_check=False,
                storage=ek.Storage.SHARED,
            )
            for j_block in range(k_block):
                j = j_block * block_size
                u_jk = ek.tile.load(
                    hfactor_out,
                    shape=(BLOCK_SIZE, BLOCK_SIZE),
                    offset=(j, k),
                    bounds_check=False,
                    storage=ek.Storage.SHARED,
                )
                a_kk = ek.tile.matmul_add(
                    ek.tile.map(ek.math.neg, ek.tile.transpose(u_jk)), u_jk, a_kk
                )

            u_kk = ek.tile.cholesky(a_kk, fill_mode=ek.FillMode.UPPER)
            ek.tile.store(
                hfactor_out,
                u_kk,
                offset=(k, k),
                bounds_check=False,
            )

            rhs = ek.tile.load(
                grad_in,
                shape=BLOCK_SIZE,
                offset=k,
                bounds_check=False,
                storage=ek.Storage.SHARED,
            )
            for j_block in range(k_block):
                j = j_block * block_size
                u_jk = ek.tile.load(
                    hfactor_out,
                    shape=(BLOCK_SIZE, BLOCK_SIZE),
                    offset=(j, k),
                    bounds_check=False,
                    storage=ek.Storage.SHARED,
                )
                y_j = ek.tile.load(
                    mgrad_out,
                    shape=BLOCK_SIZE,
                    offset=j,
                    bounds_check=False,
                    storage=ek.Storage.SHARED,
                )
                rhs = ek.tile.reshape(
                    ek.tile.matmul_add(
                        ek.tile.map(ek.math.neg, ek.tile.transpose(u_jk)),
                        ek.tile.reshape(y_j, (BLOCK_SIZE, 1)),
                        ek.tile.reshape(rhs, (BLOCK_SIZE, 1)),
                    ),
                    (BLOCK_SIZE,),
                )
            y_k = ek.tile.lower_solve(ek.tile.transpose(u_kk), rhs)
            ek.tile.store(mgrad_out, y_k, offset=k, bounds_check=False)

            for j_block in range(k_block + 1, block_count):
                j = j_block * block_size
                a_kj = ek.tile.load(
                    h_in,
                    shape=(BLOCK_SIZE, BLOCK_SIZE),
                    offset=(k, j),
                    bounds_check=False,
                    storage=ek.Storage.SHARED,
                )
                for i_block in range(k_block):
                    i = i_block * block_size
                    u_ik = ek.tile.load(
                        hfactor_out,
                        shape=(BLOCK_SIZE, BLOCK_SIZE),
                        offset=(i, k),
                        bounds_check=False,
                        storage=ek.Storage.SHARED,
                    )
                    u_ij = ek.tile.load(
                        hfactor_out,
                        shape=(BLOCK_SIZE, BLOCK_SIZE),
                        offset=(i, j),
                        bounds_check=False,
                        storage=ek.Storage.SHARED,
                    )
                    a_kj = ek.tile.matmul_add(
                        ek.tile.map(ek.math.neg, ek.tile.transpose(u_ik)),
                        u_ij,
                        a_kj,
                    )

                u_kj = ek.tile.lower_solve(
                    ek.tile.transpose(u_kk),
                    a_kj,
                )
                ek.tile.store(
                    hfactor_out,
                    u_kj,
                    offset=(k, j),
                    bounds_check=False,
                )

        for reverse_block in range(block_count):
            i = matrix_size - block_size - reverse_block * block_size
            rhs = ek.tile.load(
                mgrad_out,
                shape=BLOCK_SIZE,
                offset=i,
                bounds_check=False,
                storage=ek.Storage.SHARED,
            )
            i_block = i // block_size
            for j_block in range(i_block + 1, block_count):
                j = j_block * block_size
                u_ij = ek.tile.load(
                    hfactor_out,
                    shape=(BLOCK_SIZE, BLOCK_SIZE),
                    offset=(i, j),
                    bounds_check=False,
                    storage=ek.Storage.SHARED,
                )
                x_j = ek.tile.load(
                    mgrad_out,
                    shape=BLOCK_SIZE,
                    offset=j,
                    bounds_check=False,
                    storage=ek.Storage.SHARED,
                )
                rhs = ek.tile.reshape(
                    ek.tile.matmul_add(
                        ek.tile.map(ek.math.neg, u_ij),
                        ek.tile.reshape(x_j, (BLOCK_SIZE, 1)),
                        ek.tile.reshape(rhs, (BLOCK_SIZE, 1)),
                    ),
                    (BLOCK_SIZE,),
                )

            u_ii = ek.tile.load(
                hfactor_out,
                shape=(BLOCK_SIZE, BLOCK_SIZE),
                offset=(i, i),
                bounds_check=False,
                storage=ek.Storage.SHARED,
            )
            x_i = ek.tile.upper_solve(u_ii, rhs)
            ek.tile.store(mgrad_out, x_i, offset=i, bounds_check=False)

    return blocked_cholesky_factorize_solve_func


@lru_cache(maxsize=None)
def create_blocked_cholesky_solve_func(block_size: int, matrix_size_static: int):
    """Create a blocked upper-factor solve."""

    _validate_block_cholesky_static_args(block_size, matrix_size_static)
    BLOCK_SIZE = ek.static(int(block_size))

    @ek.func
    def blocked_cholesky_solve_func(
        hfactor_in: ek.array2d[ek.float32],
        grad_in: ek.array[ek.float32],
        matrix_size: int,
        mgrad_out: ek.array[ek.float32],
    ):
        block_count = matrix_size // block_size
        for i_block in range(block_count):
            i = i_block * block_size
            rhs = ek.tile.load(
                grad_in,
                shape=BLOCK_SIZE,
                offset=i,
                bounds_check=False,
                storage=ek.Storage.SHARED,
            )
            for j_block in range(i_block):
                j = j_block * block_size
                u_ji = ek.tile.load(
                    hfactor_in,
                    shape=(BLOCK_SIZE, BLOCK_SIZE),
                    offset=(j, i),
                    bounds_check=False,
                    storage=ek.Storage.SHARED,
                )
                y_j = ek.tile.load(
                    mgrad_out,
                    shape=BLOCK_SIZE,
                    offset=j,
                    bounds_check=False,
                    storage=ek.Storage.SHARED,
                )
                rhs = ek.tile.reshape(
                    ek.tile.matmul_add(
                        ek.tile.map(ek.math.neg, ek.tile.transpose(u_ji)),
                        ek.tile.reshape(y_j, (BLOCK_SIZE, 1)),
                        ek.tile.reshape(rhs, (BLOCK_SIZE, 1)),
                    ),
                    (BLOCK_SIZE,),
                )

            u_ii = ek.tile.load(
                hfactor_in,
                shape=(BLOCK_SIZE, BLOCK_SIZE),
                offset=(i, i),
                bounds_check=False,
                storage=ek.Storage.SHARED,
            )
            y_i = ek.tile.lower_solve(ek.tile.transpose(u_ii), rhs)
            ek.tile.store(mgrad_out, y_i, offset=i, bounds_check=False)

        for reverse_block in range(block_count):
            i = matrix_size - block_size - reverse_block * block_size
            rhs = ek.tile.load(
                mgrad_out,
                shape=BLOCK_SIZE,
                offset=i,
                bounds_check=False,
                storage=ek.Storage.SHARED,
            )
            i_block = i // block_size
            for j_block in range(i_block + 1, block_count):
                j = j_block * block_size
                u_ij = ek.tile.load(
                    hfactor_in,
                    shape=(BLOCK_SIZE, BLOCK_SIZE),
                    offset=(i, j),
                    bounds_check=False,
                    storage=ek.Storage.SHARED,
                )
                x_j = ek.tile.load(
                    mgrad_out,
                    shape=BLOCK_SIZE,
                    offset=j,
                    bounds_check=False,
                    storage=ek.Storage.SHARED,
                )
                rhs = ek.tile.reshape(
                    ek.tile.matmul_add(
                        ek.tile.map(ek.math.neg, u_ij),
                        ek.tile.reshape(x_j, (BLOCK_SIZE, 1)),
                        ek.tile.reshape(rhs, (BLOCK_SIZE, 1)),
                    ),
                    (BLOCK_SIZE,),
                )

            u_ii = ek.tile.load(
                hfactor_in,
                shape=(BLOCK_SIZE, BLOCK_SIZE),
                offset=(i, i),
                bounds_check=False,
                storage=ek.Storage.SHARED,
            )
            x_i = ek.tile.upper_solve(u_ii, rhs)
            ek.tile.store(mgrad_out, x_i, offset=i, bounds_check=False)

    return blocked_cholesky_solve_func
