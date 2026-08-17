int main(void) {
    int values[5] = {4, 7, 11, 13, 17};
    int i = 0;
    int old = values[i++]++;
    int pre = ++values[i++];
    int assigned = (values[i++] = 23);
    values[i] += old;
    return old * 10000 + pre * 1000 + assigned * 10 + values[0] + values[3];
}
