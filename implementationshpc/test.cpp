#include <iostream>
using namespace std;

int main() {
    int n = 4;
    int res = 0;

    for (int i = 0; i < n; ++i) {
        cout << "Current Value: " << res << endl;
        res += 1;
    }
    return 0;
}
