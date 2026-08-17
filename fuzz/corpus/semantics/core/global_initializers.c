int complete[6] = {2, 3, 5, 7, 11, 13};
int partial[7] = {17, 19};
int zeroed[5];

int main(void) {
    partial[5] = complete[4] + complete[5];
    zeroed[3] = partial[2] + 29;
    return complete[3] * 1000 + partial[5] * 100 + zeroed[3] * 10 + partial[6];
}
