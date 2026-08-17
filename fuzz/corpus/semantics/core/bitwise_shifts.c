int main(void) {
    int x = 0x13579b;
    int y = 0x02468a;
    int left = (x & 0x7fff) << 5;
    int right = (y | 0x10000) >> 3;
    int mixed = (left ^ right) & 0x7fffff;
    return mixed;
}
