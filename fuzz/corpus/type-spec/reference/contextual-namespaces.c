struct WORD {
    int WORD;
};

int consume(int WORD) {
    return WORD;
}

int main(void) {
    struct WORD value;
    value.WORD = 42;
    int outer = consume(value.WORD);
    {
        int WORD = outer;
        if (WORD != 42) {
            return 1;
        }
    }
    return outer != 42;
}
