_Bool from_int(int value) {
    return value;
}

_Bool from_float(float value) {
    return value;
}

int main(void) {
    _Bool a = from_int(-17);
    _Bool b = from_int(0);
    _Bool c = from_float(0.5);
    _Bool d = from_float(0.0);
    return a * 1000 + b * 100 + c * 10 + d;
}
