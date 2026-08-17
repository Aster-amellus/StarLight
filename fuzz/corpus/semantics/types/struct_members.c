struct Pair {
    int left;
    int right;
};

int main(void) {
    struct Pair pair = {17, 29};
    pair.left = pair.left + pair.right;
    pair.right = pair.left * 2 - pair.right;
    return pair.left * 100 + pair.right;
}
