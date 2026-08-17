#include "sylib.h"

#include <stdarg.h>
#include <stdio.h>

struct timeval _sysy_start;
struct timeval _sysy_end;
int _sysy_l1[_SYSY_N];
int _sysy_l2[_SYSY_N];
int _sysy_h[_SYSY_N];
int _sysy_m[_SYSY_N];
int _sysy_s[_SYSY_N];
int _sysy_us[_SYSY_N];
int _sysy_idx;

int getint(void) {
    int value = 0;
    if (scanf("%d", &value) != 1) {
        return 0;
    }
    return value;
}

int getch(void) {
    char value = 0;
    if (scanf("%c", &value) != 1) {
        return 0;
    }
    return (int)value;
}

float getfloat(void) {
    float value = 0.0f;
    if (scanf("%a", &value) != 1) {
        return 0.0f;
    }
    return value;
}

int getarray(int a[]) {
    int count = 0;
    if (scanf("%d", &count) != 1 || count < 0) {
        return 0;
    }
    for (int index = 0; index < count; ++index) {
        if (scanf("%d", &a[index]) != 1) {
            a[index] = 0;
        }
    }
    return count;
}

int getfarray(float a[]) {
    int count = 0;
    if (scanf("%d", &count) != 1 || count < 0) {
        return 0;
    }
    for (int index = 0; index < count; ++index) {
        if (scanf("%a", &a[index]) != 1) {
            a[index] = 0.0f;
        }
    }
    return count;
}

void putint(int value) {
    printf("%d", value);
}

void putch(int value) {
    printf("%c", value);
}

void putarray(int count, int a[]) {
    printf("%d:", count);
    for (int index = 0; index < count; ++index) {
        printf(" %d", a[index]);
    }
    printf("\n");
}

void putfloat(float value) {
    printf("%a", value);
}

void putfarray(int count, float a[]) {
    printf("%d:", count);
    for (int index = 0; index < count; ++index) {
        printf(" %a", a[index]);
    }
    printf("\n");
}

void putf(char format[], ...) {
    va_list args;
    va_start(args, format);
    vfprintf(stdout, format, args);
    va_end(args);
}

void before_main(void) {
    for (int index = 0; index < _SYSY_N; ++index) {
        _sysy_h[index] = 0;
        _sysy_m[index] = 0;
        _sysy_s[index] = 0;
        _sysy_us[index] = 0;
    }
    _sysy_idx = 1;
}

void after_main(void) {
    for (int index = 1; index < _sysy_idx; ++index) {
        fprintf(
            stderr,
            "Timer@%04d-%04d: %dH-%dM-%dS-%dus\n",
            _sysy_l1[index],
            _sysy_l2[index],
            _sysy_h[index],
            _sysy_m[index],
            _sysy_s[index],
            _sysy_us[index]);
        _sysy_us[0] += _sysy_us[index];
        _sysy_s[0] += _sysy_s[index];
        _sysy_us[0] %= 1000000;
        _sysy_m[0] += _sysy_m[index];
        _sysy_s[0] %= 60;
        _sysy_h[0] += _sysy_h[index];
        _sysy_m[0] %= 60;
    }
    fprintf(
        stderr,
        "TOTAL: %dH-%dM-%dS-%dus\n",
        _sysy_h[0],
        _sysy_m[0],
        _sysy_s[0],
        _sysy_us[0]);
}

void _sysy_starttime(int lineno) {
    _sysy_l1[_sysy_idx] = lineno;
    gettimeofday(&_sysy_start, NULL);
}

void _sysy_stoptime(int lineno) {
    gettimeofday(&_sysy_end, NULL);
    _sysy_l2[_sysy_idx] = lineno;
    _sysy_us[_sysy_idx] +=
        1000000 * (_sysy_end.tv_sec - _sysy_start.tv_sec) + _sysy_end.tv_usec -
        _sysy_start.tv_usec;
    _sysy_s[_sysy_idx] += _sysy_us[_sysy_idx] / 1000000;
    _sysy_us[_sysy_idx] %= 1000000;
    _sysy_m[_sysy_idx] += _sysy_s[_sysy_idx] / 60;
    _sysy_s[_sysy_idx] %= 60;
    _sysy_h[_sysy_idx] += _sysy_m[_sysy_idx] / 60;
    _sysy_m[_sysy_idx] %= 60;
    ++_sysy_idx;
}
