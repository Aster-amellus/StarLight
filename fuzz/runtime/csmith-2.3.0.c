/*
 * Integer safe-math behavior derived from Csmith 2.3.0 safe_math.h.
 *
 * Copyright (c) 2007-2011, 2013, 2014 The University of Utah
 * All rights reserved.
 *
 * Redistribution and use in source and binary forms, with or without
 * modification, are permitted provided that the following conditions are met:
 *
 * 1. Redistributions of source code must retain the above copyright notice,
 *    this list of conditions and the following disclaimer.
 * 2. Redistributions in binary form must reproduce the above copyright
 *    notice, this list of conditions and the following disclaimer in the
 *    documentation and/or other materials provided with the distribution.
 *
 * THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
 * AND ANY EXPRESS OR IMPLIED WARRANTIES ARE DISCLAIMED. IN NO EVENT SHALL THE
 * COPYRIGHT OWNER OR CONTRIBUTORS BE LIABLE FOR ANY DAMAGES ARISING IN ANY WAY
 * OUT OF THE USE OF THIS SOFTWARE.
 */

#include <stdint.h>

#define DEFINE_SIGNED_NARROW(TYPE, NAME, MINIMUM, MAXIMUM)                    \
    TYPE safe_unary_minus_func_##NAME##_s(TYPE value) { return -value; }      \
    TYPE safe_add_func_##NAME##_s_s(TYPE left, TYPE right) {                 \
        return left + right;                                                  \
    }                                                                         \
    TYPE safe_sub_func_##NAME##_s_s(TYPE left, TYPE right) {                 \
        return left - right;                                                  \
    }                                                                         \
    TYPE safe_mul_func_##NAME##_s_s(TYPE left, TYPE right) {                 \
        return left * right;                                                  \
    }                                                                         \
    TYPE safe_mod_func_##NAME##_s_s(TYPE left, TYPE right) {                 \
        if (right == 0 || (left == (MINIMUM) && right == -1)) {              \
            return left;                                                      \
        }                                                                     \
        return left % right;                                                  \
    }                                                                         \
    TYPE safe_div_func_##NAME##_s_s(TYPE left, TYPE right) {                 \
        if (right == 0 || (left == (MINIMUM) && right == -1)) {              \
            return left;                                                      \
        }                                                                     \
        return left / right;                                                  \
    }                                                                         \
    TYPE safe_lshift_func_##NAME##_s_s(TYPE left, int right) {               \
        if (left < 0 || right < 0 || right >= 32 ||                          \
            left > (MAXIMUM) >> right) {                                     \
            return left;                                                      \
        }                                                                     \
        return left << right;                                                 \
    }                                                                         \
    TYPE safe_lshift_func_##NAME##_s_u(TYPE left, unsigned int right) {      \
        if (left < 0 || right >= 32 || left > (MAXIMUM) >> right) {          \
            return left;                                                      \
        }                                                                     \
        return left << right;                                                 \
    }                                                                         \
    TYPE safe_rshift_func_##NAME##_s_s(TYPE left, int right) {               \
        if (left < 0 || right < 0 || right >= 32) {                          \
            return left;                                                      \
        }                                                                     \
        return left >> right;                                                 \
    }                                                                         \
    TYPE safe_rshift_func_##NAME##_s_u(TYPE left, unsigned int right) {      \
        if (left < 0 || right >= 32) {                                       \
            return left;                                                      \
        }                                                                     \
        return left >> right;                                                 \
    }

DEFINE_SIGNED_NARROW(int8_t, int8_t, INT8_MIN, INT8_MAX)
DEFINE_SIGNED_NARROW(int16_t, int16_t, INT16_MIN, INT16_MAX)

int32_t safe_unary_minus_func_int32_t_s(int32_t value) {
    return value == INT32_MIN ? value : -value;
}

int32_t safe_add_func_int32_t_s_s(int32_t left, int32_t right) {
    if ((right > 0 && left > INT32_MAX - right) ||
        (right < 0 && left < INT32_MIN - right)) {
        return left;
    }
    return left + right;
}

int32_t safe_sub_func_int32_t_s_s(int32_t left, int32_t right) {
    if ((right > 0 && left < INT32_MIN + right) ||
        (right < 0 && left > INT32_MAX + right)) {
        return left;
    }
    return left - right;
}

int32_t safe_mul_func_int32_t_s_s(int32_t left, int32_t right) {
    if ((left > 0 && right > 0 && left > INT32_MAX / right) ||
        (left > 0 && right <= 0 && right < INT32_MIN / left) ||
        (left <= 0 && right > 0 && left < INT32_MIN / right) ||
        (left <= 0 && right <= 0 && left != 0 && right < INT32_MAX / left)) {
        return left;
    }
    return left * right;
}

int32_t safe_mod_func_int32_t_s_s(int32_t left, int32_t right) {
    if (right == 0 || (left == INT32_MIN && right == -1)) {
        return left;
    }
    return left % right;
}

int32_t safe_div_func_int32_t_s_s(int32_t left, int32_t right) {
    if (right == 0 || (left == INT32_MIN && right == -1)) {
        return left;
    }
    return left / right;
}

int32_t safe_lshift_func_int32_t_s_s(int32_t left, int right) {
    if (left < 0 || right < 0 || right >= 32 || left > INT32_MAX >> right) {
        return left;
    }
    return left << right;
}

int32_t safe_lshift_func_int32_t_s_u(int32_t left, unsigned int right) {
    if (left < 0 || right >= 32 || left > INT32_MAX >> right) {
        return left;
    }
    return left << right;
}

int32_t safe_rshift_func_int32_t_s_s(int32_t left, int right) {
    if (left < 0 || right < 0 || right >= 32) {
        return left;
    }
    return left >> right;
}

int32_t safe_rshift_func_int32_t_s_u(int32_t left, unsigned int right) {
    if (left < 0 || right >= 32) {
        return left;
    }
    return left >> right;
}

#define DEFINE_UNSIGNED(TYPE, NAME, MAXIMUM)                                  \
    TYPE safe_unary_minus_func_##NAME##_u(TYPE value) { return -value; }      \
    TYPE safe_add_func_##NAME##_u_u(TYPE left, TYPE right) {                 \
        return left + right;                                                  \
    }                                                                         \
    TYPE safe_sub_func_##NAME##_u_u(TYPE left, TYPE right) {                 \
        return left - right;                                                  \
    }                                                                         \
    TYPE safe_mul_func_##NAME##_u_u(TYPE left, TYPE right) {                 \
        return (unsigned int)left * (unsigned int)right;                      \
    }                                                                         \
    TYPE safe_mod_func_##NAME##_u_u(TYPE left, TYPE right) {                 \
        return right == 0 ? left : left % right;                              \
    }                                                                         \
    TYPE safe_div_func_##NAME##_u_u(TYPE left, TYPE right) {                 \
        return right == 0 ? left : left / right;                              \
    }                                                                         \
    TYPE safe_lshift_func_##NAME##_u_s(TYPE left, int right) {               \
        if (right < 0 || right >= 32 || left > (MAXIMUM) >> right) {         \
            return left;                                                      \
        }                                                                     \
        return left << right;                                                 \
    }                                                                         \
    TYPE safe_lshift_func_##NAME##_u_u(TYPE left, unsigned int right) {      \
        if (right >= 32 || left > (MAXIMUM) >> right) {                      \
            return left;                                                      \
        }                                                                     \
        return left << right;                                                 \
    }                                                                         \
    TYPE safe_rshift_func_##NAME##_u_s(TYPE left, int right) {               \
        if (right < 0 || right >= 32) {                                      \
            return left;                                                      \
        }                                                                     \
        return left >> right;                                                 \
    }                                                                         \
    TYPE safe_rshift_func_##NAME##_u_u(TYPE left, unsigned int right) {      \
        if (right >= 32) {                                                    \
            return left;                                                      \
        }                                                                     \
        return left >> right;                                                 \
    }

DEFINE_UNSIGNED(uint8_t, uint8_t, UINT8_MAX)
DEFINE_UNSIGNED(uint16_t, uint16_t, UINT16_MAX)
DEFINE_UNSIGNED(uint32_t, uint32_t, UINT32_MAX)

static uint32_t crc32_table[256];
static uint32_t crc32_context;

void starlight_csmith_begin(void) {
    const uint32_t polynomial = UINT32_C(0xEDB88320);
    int index;
    int bit;

    crc32_context = UINT32_MAX;
    for (index = 0; index < 256; ++index) {
        uint32_t crc = (uint32_t)index;
        for (bit = 8; bit > 0; --bit) {
            crc = (crc & 1U) != 0 ? (crc >> 1) ^ polynomial : crc >> 1;
        }
        crc32_table[index] = crc;
    }
}

static void starlight_csmith_crc_byte(uint8_t value) {
    crc32_context = ((crc32_context >> 8) & UINT32_C(0x00FFFFFF)) ^
                    crc32_table[(crc32_context ^ value) & UINT32_C(0xFF)];
}

void starlight_csmith_crc(uint32_t value) {
    starlight_csmith_crc_byte((uint8_t)(value >> 0));
    starlight_csmith_crc_byte((uint8_t)(value >> 8));
    starlight_csmith_crc_byte((uint8_t)(value >> 16));
    starlight_csmith_crc_byte((uint8_t)(value >> 24));
}

uint32_t starlight_csmith_result(void) {
    return crc32_context ^ UINT32_MAX;
}
