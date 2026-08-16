WORD add_words(WORD left, RWORD right) {
    return left + right;
}

int main(void) {
    WORD answer = add_words(19, 23);
    return answer != 42;
}
