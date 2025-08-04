#include <fstream>
#include <string>
#include <vector>
#include <nlohmann/json.hpp>

using json = nlohmann::json;

struct Column {
    std::string name;
    std::string type;
};

struct Table {
    std::string name;
    std::vector<Column> columns;
};

class SchemaLoader {
public:
    std::vector<Table> tables;

    SchemaLoader(const std::string& schema_path) {
        std::ifstream f(schema_path);
        json data = json::parse(f);
        for (const auto& table : data["tables"]) {
            Table t;
            t.name = table["name"];
            for (const auto& col : table["columns"]) {
                t.columns.push_back({col["name"], col["type"]});
            }
            tables.push_back(t);
        }
    }

    bool validate_column(const std::string& table_name, const std::string& col_name) {
        for (const auto& table : tables) {
            if (table.name == table_name) {
                for (const auto& col : table.columns) {
                    if (col.name == col_name) return true;
                }
            }
        }
        return false;
    }
};