#include <sqlite3.h>
#include <string>
#include <vector>
#include <iostream>

class SQLiteExecutor {
private:
    sqlite3* db;

public:
    SQLiteExecutor(const std::string& db_path) {
        if (sqlite3_open(db_path.c_str(), &db) != SQLITE_OK) {
            std::cerr << "Cannot open database: " << sqlite3_errmsg(db) << std::endl;
        }
    }

    ~SQLiteExecutor() {
        sqlite3_close(db);
    }

    std::vector<std::vector<std::string>> execute(const std::string& query) {
        std::vector<std::vector<std::string>> results;
        sqlite3_stmt* stmt;
        if (sqlite3_prepare_v2(db, query.c_str(), -1, &stmt, nullptr) == SQLITE_OK) {
            int cols = sqlite3_column_count(stmt);
            while (sqlite3_step(stmt) == SQLITE_ROW) {
                std::vector<std::string> row;
                for (int i = 0; i < cols; ++i) {
                    const char* val = reinterpret_cast<const char*>(sqlite3_column_text(stmt, i));
                    row.push_back(val ? val : "");
                }
                results.push_back(row);
            }
        } else {
            std::cerr << "Query error: " << sqlite3_errmsg(db) << std::endl;
        }
        sqlite3_finalize(stmt);
        return results;
    }
};

int main() {
    SQLiteExecutor executor("test.db");
    std::string query = "SELECT * FROM customers WHERE city = 'London';";
    auto results = executor.execute(query);
    for (const auto& row : results) {
        for (const auto& col : row) {
            std::cout << col << "\t";
        }
        std::cout << std::endl;
    }
    return 0;
}