/* SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. */
/* SPDX-License-Identifier: Apache-2.0
 *
 * Output buffer and JSON primitives.
 *
 * Doubling growth, and a sticky out-of-memory flag rather than a return code
 * on every append: a serialiser that has to check each write is a serialiser
 * nobody reads. Callers check ovpc_buf_emit().
 */

#ifndef _POSIX_C_SOURCE
#define _POSIX_C_SOURCE 200809L
#endif
#include "ovpc_internal.h"

#include <locale.h>
#ifdef __APPLE__
#include <xlocale.h>
#endif
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static bool reserve(ovpc_buf* b, size_t extra)
{
    if (b->oom)
    {
        return false;
    }
    if (b->len == SIZE_MAX || extra > SIZE_MAX - b->len - 1)
    {
        b->oom = true;
        return false;
    }
    const size_t needed = b->len + extra + 1;
    if (needed <= b->cap)
    {
        return true;
    }
    size_t want = b->cap ? b->cap : 4096;
    while (want < needed)
    {
        if (want > SIZE_MAX / 2)
        {
            want = needed;
            break;
        }
        want *= 2;
    }
    char* p = (char*)realloc(b->data, want);
    if (!p)
    {
        b->oom = true;
        return false;
    }
    b->data = p;
    b->cap = want;
    return true;
}

void ovpc_buf_free(ovpc_buf* b)
{
    free(b->data);
    b->data = NULL;
    b->len = b->cap = 0;
    b->oom = false;
}

void ovpc_buf_putc(ovpc_buf* b, char c)
{
    if (reserve(b, 1))
    {
        b->data[b->len++] = c;
    }
}

void ovpc_buf_write(ovpc_buf* b, const char* s, size_t n)
{
    if (!s)
    {
        return;
    }
    if (reserve(b, n))
    {
        memcpy(b->data + b->len, s, n);
        b->len += n;
    }
}

void ovpc_buf_uint64(ovpc_buf* b, uint64_t value)
{
    char tmp[32];
    const int n = snprintf(tmp, sizeof tmp, "%llu", (unsigned long long)value);
    if (n >= 0)
    {
        ovpc_buf_write(b, tmp, (size_t)n < sizeof tmp ? (size_t)n : sizeof tmp - 1);
    }
}

void ovpc_buf_int64(ovpc_buf* b, int64_t value)
{
    char tmp[32];
    const int n = snprintf(tmp, sizeof tmp, "%lld", (long long)value);
    if (n >= 0)
    {
        ovpc_buf_write(b, tmp, (size_t)n < sizeof tmp ? (size_t)n : sizeof tmp - 1);
    }
}

void ovpc_buf_json_bool(ovpc_buf* b, bool value)
{
    if (value)
    {
        ovpc_buf_literal(b, "true");
    }
    else
    {
        ovpc_buf_literal(b, "false");
    }
}

/* The length of the well-formed UTF-8 sequence at p (RFC 3629), or 0 when
 * the bytes there are not one. Labels are copied into fixed-size storage and a
 * copy can end inside a character; its lead byte alone is not UTF-8. The
 * string is NUL terminated, and a NUL ends the check before the next read. */
static size_t utf8_sequence(const unsigned char* p)
{
    size_t length;
    unsigned char low = 0x80;
    unsigned char high = 0xBF;
    if (p[0] >= 0xC2 && p[0] <= 0xDF) length = 2;
    else if (p[0] >= 0xE0 && p[0] <= 0xEF)
    {
        length = 3;
        if (p[0] == 0xE0) low = 0xA0;       /* no overlong forms */
        else if (p[0] == 0xED) high = 0x9F; /* no surrogates */
    }
    else if (p[0] >= 0xF0 && p[0] <= 0xF4)
    {
        length = 4;
        if (p[0] == 0xF0) low = 0x90;       /* no overlong forms */
        else if (p[0] == 0xF4) high = 0x8F; /* nothing above U+10FFFF */
    }
    else return 0;
    if (p[1] < low || p[1] > high) return 0;
    for (size_t i = 2; i < length; ++i)
    {
        if (p[i] < 0x80 || p[i] > 0xBF) return 0;
    }
    return length;
}

/* Writes the JSON form of the character that starts at p and returns how many
 * bytes of the string it used. */
static size_t json_char(ovpc_buf* b, const unsigned char* p)
{
    switch (*p)
    {
    case '"': ovpc_buf_literal(b, "\\\""); return 1;
    case '\\': ovpc_buf_literal(b, "\\\\"); return 1;
    case '\n': ovpc_buf_literal(b, "\\n"); return 1;
    case '\r': ovpc_buf_literal(b, "\\r"); return 1;
    case '\t': ovpc_buf_literal(b, "\\t"); return 1;
    default: break;
    }
    if (*p < 0x20)
    {
        static const char hex_digits[] = "0123456789abcdef";
        char escape[] = "\\u0000";
        escape[4] = hex_digits[*p >> 4];
        escape[5] = hex_digits[*p & 0xf];
        ovpc_buf_write(b, escape, sizeof escape - 1);
        return 1;
    }
    if (*p < 0x80)
    {
        ovpc_buf_putc(b, (char)*p);
        return 1;
    }
    /* JSON text is UTF-8. A byte that does not start a complete character,
     * such as one left by a cut label, becomes U+FFFD, so a document a strict
     * reader would reject is never written. */
    const size_t length = utf8_sequence(p);
    if (!length)
    {
        ovpc_buf_literal(b, "\\ufffd");
        return 1;
    }
    ovpc_buf_write(b, (const char*)p, length);
    return length;
}

void ovpc_buf_json_str(ovpc_buf* b, const char* s)
{
    if (!s)
    {
        ovpc_buf_literal(b, "\"\"");
        return;
    }
    ovpc_buf_putc(b, '"');
    const unsigned char* p = (const unsigned char*)s;
    while (*p)
    {
        p += json_char(b, p);
    }
    ovpc_buf_putc(b, '"');
}

void ovpc_buf_json_num(ovpc_buf* b, double v)
{
    if (!isfinite(v))
    {
        ovpc_buf_literal(b, "null");
        return;
    }
    /* Diagnostic/status samples commonly contain zero or one. */
    if (v == 0.0 || v == 1.0)
    {
        if (signbit(v)) ovpc_buf_putc(b, '-');
        ovpc_buf_putc(b, v == 0.0 ? '0' : '1');
        return;
    }
    /* 17 significant digits is the shortest width that round-trips every
     * IEEE-754 double, and %g trims the trailing zeros it does not need. */
    char tmp[32];
    /* JSON always uses a dot. Do not change the application's global locale
     * or retain locale storage across collector shutdown/library unloading. */
#ifdef _WIN32
    _locale_t numeric = _create_locale(LC_NUMERIC, "C");
    if (!numeric) { b->oom = true; return; }
    const int n = _snprintf_l(tmp, sizeof tmp, "%.17g", numeric, v);
    _free_locale(numeric);
#else
    locale_t numeric = newlocale(LC_NUMERIC_MASK, "C", (locale_t)0);
    if (!numeric) { b->oom = true; return; }
    locale_t previous = uselocale(numeric);
    if (!previous) { freelocale(numeric); b->oom = true; return; }
    const int n = snprintf(tmp, sizeof tmp, "%.17g", v);
    uselocale(previous);
    freelocale(numeric);
#endif
    if (n < 0 || (size_t)n >= sizeof tmp)
    {
        b->oom = true;
        return;
    }
    ovpc_buf_write(b, tmp, (size_t)n);
}

size_t ovpc_buf_emit(const ovpc_buf* b, char* out, size_t cap)
{
    if (b->oom)
    {
        return 0;
    }
    if (out && cap)
    {
        const size_t n = b->len < cap - 1 ? b->len : cap - 1;
        memcpy(out, b->data ? b->data : "", n);
        out[n] = '\0';
    }
    return b->len;
}
