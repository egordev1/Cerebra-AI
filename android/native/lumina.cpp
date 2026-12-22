#include <jni.h>
#include "llama.h"
#include <algorithm>
#include <chrono>
#include <cstdint>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

namespace {
using Clock = std::chrono::steady_clock;
struct State {
    llama_model *model = nullptr;
    llama_context *ctx = nullptr;
    std::mutex lock;
    Clock::time_point deadline = Clock::time_point::max();
    ~State() { if (ctx) llama_free(ctx); if (model) llama_model_free(model); }
};
std::mutex registry_lock;
std::once_flag backend_once;
std::unordered_map<jlong, std::shared_ptr<State>> registry;
jlong next_handle = 1;
bool abort_generation(void *p) {
    return Clock::now() >= static_cast<State*>(p)->deadline;
}
void fail(JNIEnv *env, const char *msg) {
    if (env->ExceptionCheck()) return;
    if (auto t = env->FindClass("java/lang/IllegalStateException")) env->ThrowNew(t, msg);
}
std::string utf8(JNIEnv *env, jstring input) {
    if (!input) throw std::runtime_error("Missing input");
    jclass stringClass = env->FindClass("java/lang/String");
    jmethodID getBytes = env->GetMethodID(stringClass, "getBytes", "(Ljava/lang/String;)[B");
    jstring encoding = env->NewStringUTF("UTF-8");
    auto bytes = static_cast<jbyteArray>(env->CallObjectMethod(input, getBytes, encoding));
    if (env->ExceptionCheck() || !bytes) throw std::runtime_error("UTF-8 encoding failed");
    jsize n = env->GetArrayLength(bytes);
    if (n > 32768) throw std::runtime_error("Input is too long");
    std::string result(n, '\0');
    if (n) env->GetByteArrayRegion(bytes, 0, n, reinterpret_cast<jbyte*>(&result[0]));
    if (env->ExceptionCheck()) throw std::runtime_error("UTF-8 encoding failed");
    if (result.find('\0') != std::string::npos) throw std::runtime_error("Invalid NUL in input");
    return result;
}
jstring toJava(JNIEnv *env, const std::string &text) {
    jbyteArray bytes = env->NewByteArray(static_cast<jsize>(text.size()));
    if (!bytes) return nullptr;
    env->SetByteArrayRegion(bytes, 0, static_cast<jsize>(text.size()), reinterpret_cast<const jbyte*>(text.data()));
    jclass klass = env->FindClass("java/lang/String");
    jmethodID ctor = env->GetMethodID(klass, "<init>", "([BLjava/lang/String;)V");
    jstring encoding = env->NewStringUTF("UTF-8");
    return static_cast<jstring>(env->NewObject(klass, ctor, bytes, encoding));
}
std::shared_ptr<State> get(jlong handle) {
    std::lock_guard<std::mutex> g(registry_lock);
    auto it = registry.find(handle);
    if (it == registry.end()) throw std::runtime_error("Model is not open");
    return it->second;
}
std::string generate(State &s, const std::string &prompt, int maxTokens) {
    std::lock_guard<std::mutex> guard(s.lock);
    s.deadline = Clock::now() + std::chrono::seconds(90);
    llama_kv_self_clear(s.ctx);
    // Frontend provides a complete Qwen ChatML turn (including history).
    // Parse special tokens, without adding an additional template layer.
    const llama_vocab *vocab = llama_model_get_vocab(s.model);
    int size = llama_tokenize(vocab, prompt.data(), prompt.size(), nullptr, 0, false, true);
    if (size >= 0) throw std::runtime_error("Tokenization failed");
    std::vector<llama_token> ids(-size);
    int count = llama_tokenize(vocab, prompt.data(), prompt.size(), ids.data(), ids.size(), false, true);
    if (count <= 0) throw std::runtime_error("Empty prompt");
    int remaining = static_cast<int>(llama_n_ctx(s.ctx)) - count;
    if (remaining < 8) throw std::runtime_error("Prompt too long for selected context");
    maxTokens = std::min({std::max(1,maxTokens), remaining, 256});
    int batch = static_cast<int>(llama_n_batch(s.ctx));
    for (int i=0; i<count; i+=batch) {
        auto b = llama_batch_get_one(ids.data()+i, std::min(batch,count-i));
        if (llama_decode(s.ctx,b) != 0) throw std::runtime_error("Prompt evaluation failed or timed out");
    }
    std::unique_ptr<llama_sampler,decltype(&llama_sampler_free)> sampler(llama_sampler_chain_init(llama_sampler_chain_default_params()),llama_sampler_free);
    if (!sampler) throw std::runtime_error("Sampler allocation failed");
    llama_sampler_chain_add(sampler.get(),llama_sampler_init_top_k(40));
    llama_sampler_chain_add(sampler.get(),llama_sampler_init_top_p(0.9f,1));
    llama_sampler_chain_add(sampler.get(),llama_sampler_init_temp(0.65f));
    llama_sampler_chain_add(sampler.get(),llama_sampler_init_dist(LLAMA_DEFAULT_SEED));
    std::string output;
    for (int i=0; i<maxTokens; ++i) {
        if (abort_generation(&s)) break;
        llama_token token = llama_sampler_sample(sampler.get(),s.ctx,-1);
        if (llama_vocab_is_eog(vocab,token)) break;
        char buf[256];
        int len = llama_token_to_piece(vocab,token,buf,sizeof(buf),0,false);
        if (len >= 0) output.append(buf,len);
        else {
            if (len < -4096) throw std::runtime_error("Invalid token piece");
            std::vector<char> piece(-len);
            len=llama_token_to_piece(vocab,token,piece.data(),piece.size(),0,false);
            if (len < 0) throw std::runtime_error("Token conversion failed");
            output.append(piece.data(),len);
        }
        if (i+1<maxTokens && llama_decode(s.ctx,llama_batch_get_one(&token,1))!=0) {
            if (abort_generation(&s)) break;
            throw std::runtime_error("Generation failed");
        }
    }
    if (output.empty()) throw std::runtime_error("No reply generated");
    return output;
}
}
extern "C" JNIEXPORT jlong JNICALL Java_dev_egor_cerebra_Lumina_open(JNIEnv *env,jclass,jstring path,jint context,jint threads) {
    try {
        std::string file = utf8(env,path);
        auto state = std::make_shared<State>();
        std::call_once(backend_once, [] { llama_backend_init(); });
        auto mp=llama_model_default_params();
        mp.n_gpu_layers=0; mp.use_mmap=true;
        state->model=llama_model_load_from_file(file.c_str(),mp);
        if (!state->model) throw std::runtime_error("GGUF model could not be loaded");
        auto cp=llama_context_default_params();
        cp.n_ctx=std::min(4096,std::max(512,static_cast<int>(context)));
        cp.n_batch=128; cp.n_ubatch=128;
        cp.n_threads=cp.n_threads_batch=std::min(4,std::max(1,static_cast<int>(threads)));
        cp.abort_callback=abort_generation;
        cp.abort_callback_data=state.get();
        state->ctx=llama_init_from_model(state->model,cp);
        if (!state->ctx) throw std::runtime_error("Cannot allocate the GGUF context");
        std::lock_guard<std::mutex> lock(registry_lock);
        jlong id=next_handle++;
        registry.emplace(id,std::move(state));
        return id;
    } catch (const std::exception &e) { fail(env,e.what()); }
    catch (...) { fail(env,"Unknown native error"); }
    return 0;
}
extern "C" JNIEXPORT jstring JNICALL Java_dev_egor_cerebra_Lumina_reply(JNIEnv *env,jclass,jlong handle,jstring prompt,jint maxTokens) {
    try { auto s=get(handle); return toJava(env,generate(*s,utf8(env,prompt),maxTokens)); }
    catch (const std::exception &e) { fail(env,e.what()); }
    catch (...) { fail(env,"Unknown native error"); }
    return nullptr;
}
extern "C" JNIEXPORT void JNICALL Java_dev_egor_cerebra_Lumina_close(JNIEnv *,jclass,jlong handle) {
    std::shared_ptr<State> old;
    { std::lock_guard<std::mutex> lock(registry_lock); auto it=registry.find(handle);
      if (it!=registry.end()) { old=std::move(it->second); registry.erase(it); } }
}
