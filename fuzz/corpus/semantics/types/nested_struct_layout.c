struct Outer {
    unsigned char lead;
    struct {
        unsigned char x;
        unsigned short y;
    } inner;
    long tail;
};

int main(void) {
    struct Outer value;
    value.lead = 2;
    value.inner.x = 3;
    value.inner.y = 0x4455U;
    value.tail = 70000L;
    value.inner.y = value.inner.y + value.inner.x;
    if (value.lead != 2U || value.inner.y != 0x4458U) {
        return 1;
    }
    return value.tail == 70000L;
}
