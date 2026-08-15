int main() {
    int a[4] = {4, 7, 11, 13};
    int i = 0;
    int old = a[i++]++;
    int pre = ++a[i++];
    int assigned = (a[i++] = 17);
    return old * 100 + pre * 10 + assigned + a[0] + a[1] + a[2] + a[3];
}
