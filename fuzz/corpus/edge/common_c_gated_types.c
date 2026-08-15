typedef int I;
typedef I Matrix[2][3];
int main(void) {
    Matrix m = {{1, 2, 3}, {4, 5, 6}};
    return m[1][2] - m[0][1];
}
