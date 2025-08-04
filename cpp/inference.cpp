#include <tiny_dnn/tiny_dnn.h>
#include <vector>
#include <string>
#include <fstream>
#include <sstream>
#include <nlohmann/json.hpp>
#include "schema_loader.cpp"

using namespace tiny_dnn;
using json = nlohmann::json;

class Tokenizer {
public:
    std::map<std::string, int> word2idx;
    std::map<int, std::string> idx2word;
    std::map<std::string, int> sql_word2idx;
    std::map<int, std::string> sql_idx2word;

    Tokenizer(const std::string& vocab_path) {
        std::ifstream f(vocab_path);
        json vocab = json::parse(f);
        word2idx = vocab["word2idx"].get<std::map<std::string, int>>();
        idx2word = vocab["idx2word"].get<std::map<int, std::string>>();
        sql_word2idx = vocab["sql_word2idx"].get<std::map<std::string, int>>();
        sql_idx2word = vocab["sql_idx2word"].get<std::map<int, std::string>>();
    }

    std::vector<int> tokenize_nl(const std::string& text) {
        std::vector<int> tokens;
        std::stringstream ss(text);
        std::string word;
        while (ss >> word) {
            std::transform(word.begin(), word.end(), word.begin(), ::tolower);
            tokens.push_back(word2idx.count(word) ? word2idx[word] : word2idx["<UNK>"]);
        }
        tokens.push_back(word2idx["<EOS>"]);
        return tokens;
    }

    std::string detokenize_sql(const std::vector<int>& indices) {
        std::string query;
        for (int idx : indices) {
            if (idx == sql_word2idx["<EOS>"]) break;
            query += sql_idx2word[idx] + " ";
        }
        return query;
    }
};

class NL2SQL {
private:
    network<sequential> encoder;
    network<sequential> decoder;
    int hidden_size = 256;
    int embed_size = 128;
    Tokenizer tokenizer;
    SchemaLoader schema;

public:
    NL2SQL(const std::string& model_path, const std::string& vocab_path, const std::string& schema_path)
        : tokenizer(vocab_path), schema(schema_path) {
        // Define encoder: Embedding + LSTM
        encoder << vec2vec(embed_size, word2idx.size())
                << lstm(word2idx.size(), hidden_size);
        // Define decoder: Embedding + LSTM + Linear
        decoder << vec2vec(embed_size, sql_word2idx.size())
                << lstm(sql_word2idx.size(), hidden_size)
                << fully_connected_layer(hidden_size, sql_word2idx.size());
        // Load weights (exported from PyTorch as binary)
        std::ifstream ifs(model_path, std::ios::binary);
        encoder.load(ifs);
        decoder.load(ifs);
    }

    std::string infer(const std::string& nl_query) {
        // Tokenize input
        std::vector<int> src = tokenizer.tokenize_nl(nl_query);
        vec_t input(src.begin(), src.end());
        
        // Encode
        vec_t hidden = encoder.predict(input);
        
        // Decode
        std::vector<int> sql_tokens;
        int input_token = tokenizer.sql_word2idx["<SOS>"];
        for (int t = 0; t < 20; ++t) {  // Max length
            vec_t decoder_input = {static_cast<float>(input_token)};
            vec_t output = decoder.predict(decoder_input);
            int pred_token = static_cast<int>(std::distance(output.begin(), 
                std::max_element(output.begin(), output.end())));
            if (pred_token == tokenizer.sql_word2idx["<EOS>"]) break;
            sql_tokens.push_back(pred_token);
            input_token = pred_token;
        }
        
        return tokenizer.detokenize_sql(sql_tokens);
    }
};

int main() {
    NL2SQL model("nl2sql_model.bin", "vocab.json", "../data/schema.json");
    std::string nl_query = "List customers from London";
    std::string sql_query = model.infer(nl_query);
    std::cout << "NL Query: " << nl_query << std::endl;
    std::cout << "SQL Query: " << sql_query << std::endl;
    return 0;
}