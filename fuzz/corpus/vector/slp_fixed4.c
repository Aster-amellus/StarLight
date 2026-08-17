int input[4] = {13, 29, 47, 71};
int output[4];
int guard;

int read_output_other(int depth);

int output_checksum(void) {
    return output[0] + output[1] * 3 + output[2] * 5 + output[3] * 7;
}

int read_output(int depth) {
    if (depth == 0) {
        return output_checksum();
    }
    return read_output_other(depth - 1);
}

int read_output_other(int depth) {
    if (depth == 0) {
        return output_checksum();
    }
    return read_output(depth - 1);
}

int main(void) {
    output[0] = input[0] + 3;
    output[1] = input[1] + 3;
    output[2] = input[2] + 3;
    output[3] = input[3] + 3;
    return read_output(guard);
}
