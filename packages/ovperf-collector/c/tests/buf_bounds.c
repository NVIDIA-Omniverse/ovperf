/* SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. */
/* SPDX-License-Identifier: Apache-2.0 */
#ifndef _POSIX_C_SOURCE
#define _POSIX_C_SOURCE 200809L
#endif
#include "../src/ovpc_internal.h"
#include <float.h>
#include <locale.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* Reject synthetic, near-SIZE_MAX growth without requesting real memory.
 * Include the writer here so the same test works without linker wrapping. */
static bool fail_allocations;
static size_t allocation_size;
static unsigned int allocation_calls;

static void* test_realloc(void* ptr, size_t size)
{
    allocation_size = size;
    ++allocation_calls;
    return fail_allocations ? NULL : realloc(ptr, size);
}

#define realloc test_realloc
#include "../src/ovpc_buf.c"
#undef realloc

#define CHECK(c) do { if (!(c)) { fprintf(stderr, "line %d: %s\n", __LINE__, #c); return 1; } } while (0)

static int explicit_spans(void)
{
    ovpc_buf b = {0};
    char out[16];
    ovpc_buf_write(&b, NULL, 0);
    ovpc_buf_write(&b, NULL, SIZE_MAX);
    CHECK(!b.data && !b.len && !b.cap && !b.oom);
    ovpc_buf_literal(&b, "");
    CHECK(b.data && !b.len && b.cap == 4096 && !b.oom);
    CHECK(ovpc_buf_emit(&b, out, sizeof out) == 0 && out[0] == '\0');

    const char span[] = {'a', '\0', 'b'};
    ovpc_buf_write(&b, span, sizeof span);
    ovpc_buf_literal(&b, "tail");
    static const char expected[] = {'a', '\0', 'b', 't', 'a', 'i', 'l', '\0'};
    memset(out, '?', sizeof out);
    CHECK(ovpc_buf_emit(&b, out, sizeof out) == sizeof expected - 1);
    CHECK(memcmp(out, expected, sizeof expected) == 0 && out[sizeof expected] == '?');
    CHECK(ovpc_buf_emit(&b, NULL, SIZE_MAX) == sizeof expected - 1);
    out[0] = '?';
    CHECK(ovpc_buf_emit(&b, out, 0) == sizeof expected - 1 && out[0] == '?');
    CHECK(ovpc_buf_emit(&b, out, 1) == sizeof expected - 1 && out[0] == '\0');
    memset(out, '?', sizeof out);
    CHECK(ovpc_buf_emit(&b, out, 4) == sizeof expected - 1);
    CHECK(memcmp(out, span, sizeof span) == 0 && out[3] == '\0' && out[4] == '?');
    ovpc_buf_free(&b);
    CHECK(!b.data && !b.len && !b.cap && !b.oom);
    return 0;
}

static int normal_growth(void)
{
    ovpc_buf b = {0};
    char span[4095], out[8193];
    memset(span, 'x', sizeof span);
    ovpc_buf_write(&b, span, sizeof span);
    CHECK(b.len == 4095 && b.cap == 4096 && !b.oom);
    ovpc_buf_putc(&b, 'y');
    CHECK(b.len == 4096 && b.cap == 8192 && !b.oom);
    ovpc_buf_write(&b, span, sizeof span);
    CHECK(b.len == 8191 && b.cap == 8192 && !b.oom);
    ovpc_buf_putc(&b, 'z');
    CHECK(b.len == 8192 && b.cap == 16384 && !b.oom);
    CHECK(ovpc_buf_emit(&b, out, sizeof out) == 8192);
    CHECK(memcmp(out, span, sizeof span) == 0 && out[4095] == 'y');
    CHECK(memcmp(out + 4096, span, sizeof span) == 0);
    CHECK(out[8191] == 'z' && out[8192] == '\0');
    ovpc_buf_free(&b);
    return 0;
}

static int check_json_string(const char* input, const char* expected, size_t length)
{
    ovpc_buf b = {0};
    char out[256];
    ovpc_buf_json_str(&b, input);
    CHECK(ovpc_buf_emit(&b, out, sizeof out) == length);
    CHECK(memcmp(out, expected, length + 1) == 0);
    ovpc_buf_free(&b);
    return 0;
}

#define CHECK_JSON(input, expected) CHECK(check_json_string((input), (expected), sizeof(expected) - 1) == 0)

static int json_output(void)
{
    CHECK_JSON(NULL, "\"\"");
    CHECK_JSON("", "\"\"");
    CHECK_JSON("text", "\"text\"");
    CHECK_JSON("\"\\\n\r\t", "\"\\\"\\\\\\n\\r\\t\"");
    CHECK_JSON("\xc3\xa9", "\"\xc3\xa9\"");
    /* Complete characters of every length stay as they are. */
    CHECK_JSON("\xe2\x82\xac \xf0\x9f\x98\x80", "\"\xe2\x82\xac \xf0\x9f\x98\x80\"");
    /* A label cut inside a character, as fixed-size storage can leave it,
     * still produces valid UTF-8: the incomplete lead byte becomes U+FFFD. */
    CHECK_JSON("abc\xc3", "\"abc\\ufffd\"");
    CHECK_JSON("ab\xe2\x82", "\"ab\\ufffd\\ufffd\"");
    /* Stray continuation bytes, overlong forms, surrogates and values above
     * U+10FFFF are not UTF-8 either. */
    CHECK_JSON("\x80", "\"\\ufffd\"");
    CHECK_JSON("\xc0\xaf", "\"\\ufffd\\ufffd\"");
    CHECK_JSON("\xed\xa0\x80", "\"\\ufffd\\ufffd\\ufffd\"");
    CHECK_JSON("\xf4\x90\x80\x80", "\"\\ufffd\\ufffd\\ufffd\\ufffd\"");
    CHECK_JSON("\x01\x02\x03\x04\x05\x06\x07\x08\x09\x0a\x0b\x0c\x0d\x0e\x0f"
               "\x10\x11\x12\x13\x14\x15\x16\x17\x18\x19\x1a\x1b\x1c\x1d\x1e\x1f",
               "\"\\u0001\\u0002\\u0003\\u0004\\u0005\\u0006\\u0007\\u0008"
               "\\t\\n\\u000b\\u000c\\r\\u000e\\u000f"
               "\\u0010\\u0011\\u0012\\u0013\\u0014\\u0015\\u0016\\u0017"
               "\\u0018\\u0019\\u001a\\u001b\\u001c\\u001d\\u001e\\u001f\"");

    ovpc_buf b = {0};
    char out[256];
    ovpc_buf_putc(&b, '[');
    ovpc_buf_uint64(&b, 0);
    ovpc_buf_putc(&b, ',');
    ovpc_buf_uint64(&b, UINT64_MAX);
    ovpc_buf_putc(&b, ',');
    ovpc_buf_int64(&b, INT64_MIN);
    ovpc_buf_putc(&b, ',');
    ovpc_buf_int64(&b, INT64_MAX);
    ovpc_buf_putc(&b, ',');
    ovpc_buf_json_bool(&b, true);
    ovpc_buf_putc(&b, ',');
    ovpc_buf_json_bool(&b, false);
    ovpc_buf_putc(&b, ',');
    ovpc_buf_json_num(&b, 0.0);
    ovpc_buf_putc(&b, ',');
    ovpc_buf_json_num(&b, 1.0);
    ovpc_buf_putc(&b, ',');
    ovpc_buf_json_num(&b, 1.25);
    ovpc_buf_putc(&b, ',');
    ovpc_buf_json_num(&b, -0.0);
    ovpc_buf_putc(&b, ',');
    ovpc_buf_json_num(&b, DBL_MIN);
    ovpc_buf_putc(&b, ',');
    ovpc_buf_json_num(&b, DBL_MAX);
    ovpc_buf_putc(&b, ',');
    ovpc_buf_json_num(&b, NAN);
    ovpc_buf_putc(&b, ',');
    ovpc_buf_json_num(&b, INFINITY);
    ovpc_buf_putc(&b, ',');
    ovpc_buf_json_num(&b, -INFINITY);
    ovpc_buf_putc(&b, ']');
    static const char expected[] =
        "[0,18446744073709551615,-9223372036854775808,9223372036854775807,"
        "true,false,0,1,1.25,-0,2.2250738585072014e-308,1.7976931348623157e+308,null,null,null]";
    CHECK(ovpc_buf_emit(&b, out, sizeof out) == sizeof expected - 1);
    CHECK(memcmp(out, expected, sizeof expected) == 0);
    ovpc_buf_free(&b);
    return 0;
}

static int size_overflow(void)
{
    static const struct { size_t len, extra; } cases[] = {
        {0, SIZE_MAX}, {7, SIZE_MAX - 7}, {SIZE_MAX - 1, 1}, {SIZE_MAX, 0}
    };
    for (size_t i = 0; i < sizeof cases / sizeof cases[0]; ++i)
    {
        char sentinel = '?';
        ovpc_buf b = {&sentinel, cases[i].len, 1, false};
        allocation_calls = 0;
        ovpc_buf_write(&b, "x", cases[i].extra);
        CHECK(b.oom && b.data == &sentinel && b.len == cases[i].len && b.cap == 1);
        CHECK(sentinel == '?' && allocation_calls == 0);
        char out = '?';
        CHECK(ovpc_buf_emit(&b, &out, 1) == 0 && out == '?');
    }
    char sentinel = '?';
    ovpc_buf b = {&sentinel, SIZE_MAX - 1, 1, false};
    ovpc_buf_putc(&b, 'x');
    CHECK(b.oom && b.len == SIZE_MAX - 1 && sentinel == '?');
    return 0;
}

static int json_numeric_locale(void)
{
    char original[256];
    const char* current = setlocale(LC_NUMERIC, NULL);
    CHECK(current && strlen(current) < sizeof original);
    strcpy(original, current);
    const char* candidates[] = {
        "en_DK.UTF-8", "en_DK.utf8", "de_DE.UTF-8", "fr_FR.UTF-8",
        "German_Germany.1252", "French_France.1252"
    };
    bool exercised = false;
    for (size_t i = 0; i < sizeof candidates / sizeof *candidates; ++i)
    {
        if (!setlocale(LC_NUMERIC, candidates[i])) continue;
        if (!strcmp(localeconv()->decimal_point, ".")) continue;
        exercised = true;
        CHECK(json_output() == 0);
        /* Serialization must not change the application's numeric locale. */
        CHECK(strcmp(localeconv()->decimal_point, ".") != 0);
    }
    CHECK(setlocale(LC_NUMERIC, original));
    puts(exercised ? "Decimal-comma JSON output checked" :
                     "Decimal-comma locale unavailable; locale case skipped");
    return 0;
}

static int failed_growth_is_sticky(void)
{
    ovpc_buf b = {0};
    ovpc_buf_literal(&b, "keep");
    char* data = b.data;
    const size_t cap = b.cap;
    allocation_calls = 0;
    fail_allocations = true;
    /* The total still fits size_t, but doubling eventually would wrap. */
    ovpc_buf_write(&b, "x", SIZE_MAX - b.len - 1);
    CHECK(b.oom && allocation_calls == 1 && allocation_size == SIZE_MAX);
    CHECK(b.data == data && b.cap == cap && b.len == sizeof "keep" - 1);
    CHECK(memcmp(b.data, "keep", b.len) == 0);
    fail_allocations = false;
    ovpc_buf_write(&b, NULL, 0);
    ovpc_buf_write(&b, "tail", sizeof "tail" - 1);
    ovpc_buf_putc(&b, 'x');
    ovpc_buf_uint64(&b, UINT64_MAX);
    ovpc_buf_int64(&b, INT64_MIN);
    ovpc_buf_json_bool(&b, true);
    ovpc_buf_json_str(&b, NULL);
    ovpc_buf_json_str(&b, "\x01");
    ovpc_buf_json_num(&b, 1.25);
    CHECK(b.oom && allocation_calls == 1 && b.data == data && b.cap == cap);
    CHECK(b.len == sizeof "keep" - 1 && memcmp(b.data, "keep", b.len) == 0);
    char out = '?';
    CHECK(ovpc_buf_emit(&b, &out, 1) == 0 && out == '?');
    ovpc_buf_free(&b);
    CHECK(!b.data && !b.len && !b.cap && !b.oom);
    return 0;
}

int main(void)
{
    CHECK(explicit_spans() == 0);
    CHECK(normal_growth() == 0);
    CHECK(json_output() == 0);
    CHECK(json_numeric_locale() == 0);
    CHECK(size_overflow() == 0);
    CHECK(failed_growth_is_sticky() == 0);
    return 0;
}
