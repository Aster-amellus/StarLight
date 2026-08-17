int main(void) {
    int a = -137;
    int b = 11;
    int c = 203;
    int q1 = a / b;
    int r1 = a % b;
    int q2 = c / -9;
    int r2 = c % -9;
    return (q1 + 20) * 1000 + (r1 + 20) * 100 + (q2 + 30) * 10 + (r2 + 10);
}
