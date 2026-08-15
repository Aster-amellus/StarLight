typedef int I;
typedef I Row[4];

int main(void) {
    Row values = {1, 2, 3, 4};
    I total = 0;
    for (I i = 0; i < 4; i++) {
        total += values[i];
    }
    return total;
}
