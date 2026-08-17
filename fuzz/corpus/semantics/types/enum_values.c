enum State {
    STATE_ZERO,
    STATE_FIVE = 5,
    STATE_SIX,
    STATE_MASK = (STATE_SIX << 3) | 3,
};

int main(void) {
    enum State state = STATE_SIX;
    int result = state * 100 + STATE_MASK;
    return result;
}
