#include <sstream>
#include <stdexcept>
#include <string>

static int test_throw_catch(int x) {
    if (x < 0) {
        throw std::runtime_error("neg");
    }
    if (x == 0) {
        throw 42;
    }
    return x * 2;
}

int main() {
    std::ostringstream oss;
    oss << "val=" << 123 << ":" << "ok";
    if (oss.str() != "val=123:ok") {
        return 10;
    }

    std::istringstream iss("77 world");
    int n = 0;
    std::string word;
    iss >> n >> word;
    if (n != 77 || word != "world") {
        return 11;
    }

    int caught_int = 0;
    try {
        (void)test_throw_catch(0);
    } catch (int e) {
        caught_int = e;
    }
    if (caught_int != 42) {
        return 12;
    }

    std::string caught_msg;
    try {
        (void)test_throw_catch(-1);
    } catch (const std::runtime_error &e) {
        caught_msg = e.what();
    }
    if (caught_msg != "neg") {
        return 13;
    }

    if (test_throw_catch(5) != 10) {
        return 14;
    }
    return 0;
}
