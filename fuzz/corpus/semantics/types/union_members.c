union Number {
    int signed_value;
    unsigned int unsigned_value;
};

int main(void) {
    union Number first;
    union Number second;
    first.signed_value = -37;
    second.unsigned_value = 4000000000U;
    if (first.signed_value != -37) {
        return 1;
    }
    return second.unsigned_value == 4000000000U;
}
