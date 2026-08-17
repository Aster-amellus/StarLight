int main(void) {
    int matrix[3][4] = {
        {1, 2, 3, 4},
        {5, 6, 7, 8},
        {9, 10, 11, 12},
    };
    int total = 0;
    int row = 0;
    while (row < 3) {
        int column = 0;
        while (column < 4) {
            total = total + matrix[row][column] * (row + column + 1);
            column = column + 1;
        }
        row = row + 1;
    }
    matrix[1][2] = total;
    return matrix[1][2] + matrix[2][3];
}
