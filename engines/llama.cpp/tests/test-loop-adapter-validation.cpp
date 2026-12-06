// Unit checks for the loop adapter and state validation helpers.

#include "../src/llama-impl.h"
#include "llama.h"

#include <cmath>
#include <cstdio>
#include <string>

static std::string captured;

static void capture_log(ggml_log_level, const char * text, void *) {
    captured += text;
}

static int require(bool ok, const char * what) {
    if (!ok) {
        printf("FAILED: %s\n", what);
        return 1;
    }
    return 0;
}

int main() {
    {
        const float finite[] = { 1.0f, -2.0f, 0.0f };
        size_t bad = 0;
        if (require(llama_logits_are_finite(finite, 3, &bad), "finite logits accepted")) {
            return 1;
        }

        const float broken[] = { 1.0f, NAN, INFINITY };
        if (require(!llama_logits_are_finite(broken, 3, &bad), "non-finite logits rejected") ||
            require(bad == 1, "first non-finite index")) {
            return 1;
        }

        bool caught = false;
        try {
            llama_check_logits_finite(broken, 3, 7);
        } catch (const std::exception & err) {
            caught = true;
            const std::string msg = err.what();
            if (require(msg == "logits for output 7 contain a non-finite value at index 1", "logits error message")) {
                return 1;
            }
            printf("ok: %s\n", msg.c_str());
        }
        if (require(caught, "non-finite logits rejected with an error")) {
            return 1;
        }
    }

    {
        bool caught = false;
        try {
            llama_loop_adapter_check_identity("base-a|10|20", "base-b|10|20");
        } catch (const std::exception & err) {
            caught = true;
            const std::string msg = err.what();
            if (require(msg == "loop adapter: base checkpoint identity is 'base-a|10|20', but the model is 'base-b|10|20'",
                        "identity error message")) {
                return 1;
            }
            printf("ok: %s\n", msg.c_str());
        }
        if (require(caught, "mismatched adapter identity rejected")) {
            return 1;
        }

        // the matching case must not throw
        llama_loop_adapter_check_identity("base-a|10|20", "base-a|10|20");
    }

    {
        llama_log_set(capture_log, nullptr);
        captured.clear();
        if (require(!llama_state_check_layer_count(5, 3, "test_state_read"), "mismatched layer count rejected") ||
            require(captured.find("mismatched layer count (5 instead of 3)") != std::string::npos, "layer count message") ||
            require(llama_state_check_layer_count(3, 3, "test_state_read"), "matching layer count accepted")) {
            return 1;
        }
        printf("ok: %s", captured.c_str());
        llama_log_set(nullptr, nullptr);
    }

    printf("all passed\n");
    return 0;
}
