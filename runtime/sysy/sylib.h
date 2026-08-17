#ifndef STARLIGHT_SYSY_RUNTIME_SYLIB_H
#define STARLIGHT_SYSY_RUNTIME_SYLIB_H

#include <sys/time.h>

int getint(void);
int getch(void);
float getfloat(void);
int getarray(int a[]);
int getfarray(float a[]);

void putint(int a);
void putch(int a);
void putarray(int n, int a[]);
void putfloat(float a);
void putfarray(int n, float a[]);
void putf(char a[], ...);

#define starttime() _sysy_starttime(__LINE__)
#define stoptime() _sysy_stoptime(__LINE__)
#define _SYSY_N 1024

extern struct timeval _sysy_start;
extern struct timeval _sysy_end;
extern int _sysy_l1[_SYSY_N];
extern int _sysy_l2[_SYSY_N];
extern int _sysy_h[_SYSY_N];
extern int _sysy_m[_SYSY_N];
extern int _sysy_s[_SYSY_N];
extern int _sysy_us[_SYSY_N];
extern int _sysy_idx;

void before_main(void) __attribute__((constructor));
void after_main(void) __attribute__((destructor));
void _sysy_starttime(int lineno);
void _sysy_stoptime(int lineno);

#endif
