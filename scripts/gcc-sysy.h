#ifndef STARLIGHT_GCC_SYSY_H
#define STARLIGHT_GCC_SYSY_H

int getint(void);
int getch(void);
int getarray(int a[]);
float getfloat(void);
int getfarray(float a[]);

void putint(int a);
void putch(int a);
void putarray(int n, int a[]);
void putfloat(float a);
void putfarray(int n, float a[]);
void putf(char a[], ...);

void _sysy_starttime(int lineno);
void _sysy_stoptime(int lineno);

#define starttime() _sysy_starttime(__LINE__)
#define stoptime() _sysy_stoptime(__LINE__)

#endif
