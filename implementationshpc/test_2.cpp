#include <iostream>

int main() {
    int a = 10;
    int& b = a;
    
    std::cout << "Adress of b: " << &b << std::endl;
    std::cout << "Adress of a: " << &a << std::endl;
    std::cout << "Size of the adress: " << sizeof(&b) << std::endl;

    return 0;
}
