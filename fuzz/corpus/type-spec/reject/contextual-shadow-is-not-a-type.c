int main(void) {
    WORD outer = 1;
    {
        int WORD = outer;
        WORD inner = 2;
        return inner;
    }
}
