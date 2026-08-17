struct Triple {
    int x;
    int y;
    int z;
};

int main(void) {
    struct Triple first = {.z = 30, .x = 10, .y = 20};
    struct Triple second = {.y = 7, 11};
    return first.x + first.y * 10 + first.z * 100 +
           second.x * 10000 + second.y * 100000 + second.z * 1000000;
}
