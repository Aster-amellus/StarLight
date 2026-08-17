float polynomial(float x) {
    return (x * x + 2.5) * x - 1.25;
}

int main(void) {
    float a = polynomial(3.0);
    float b = polynomial(-2.0);
    int result = 0;
    if (a == 33.25) {
        result = result + 1;
    }
    if (b == -14.25) {
        result = result + 2;
    }
    if ((a + b) == 19.0) {
        result = result + 4;
    }
    return result;
}
