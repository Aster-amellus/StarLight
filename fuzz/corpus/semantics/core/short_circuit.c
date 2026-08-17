int calls;

int mark(int value) {
    calls = calls + 1;
    return value;
}

int main(void) {
    int value = 0;
    if (0 && mark(7)) {
        value = 100;
    }
    if (1 || mark(9)) {
        value = value + 3;
    }
    if (mark(0) || mark(5)) {
        value = value + 11;
    }
    return value * 10 + calls;
}
