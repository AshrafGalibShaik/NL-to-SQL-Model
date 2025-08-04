import torch
import sqlite3
from tokenizer import Tokenizer
from train import Seq2Seq

def evaluate(model, tokenizer, nl_query, device='cpu'):
    model.eval()
    with torch.no_grad():
        # Tokenize input
        src = torch.tensor([tokenizer.tokenize_nl(nl_query) + [2]]).to(device)  # <EOS>
        tgt_len = 20  # Max SQL length for inference
        outputs = torch.zeros(1, tgt_len, len(tokenizer.sql_word2idx)).to(device)
        input = torch.tensor([1]).to(device)  # <SOS>
        hidden, cell = model.encoder(model.encoder_embedding(src), None)[1]
        
        # Decode
        sql_tokens = []
        for t in range(tgt_len):
            input_embedded = model.decoder_embedding(input).unsqueeze(1)
            output, (hidden, cell) = model.decoder(input_embedded, (hidden, cell))
            output = model.fc(output.squeeze(1))
            pred_token = output.argmax(1).item()
            if pred_token == 2:  # <EOS>
                break
            sql_tokens.append(pred_token)
            input = torch.tensor([pred_token]).to(device)
        
        sql_query = ' '.join(tokenizer.detokenize_sql(sql_tokens))
        return sql_query

def execute_sql(db_path, query):
    try:
        conn = sqlite3.connect(db_path)
        cursor = conn.cursor()
        cursor.execute(query)
        results = cursor.fetchall()
        conn.close()
        return results
    except Exception as e:
        return f"Error: {str(e)}"

if __name__ == '__main__':
    # Initialize
    tokenizer = Tokenizer('../data/dataset.json')
    model = Seq2Seq(
        input_vocab_size=len(tokenizer.word2idx),
        output_vocab_size=len(tokenizer.sql_word2idx),
        hidden_size=256,
        embed_size=128
    )
    model.load_state_dict(torch.load('nl2sql_model.pth'))
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = model.to(device)
    
    # Test query
    nl_query = "List customers from London"
    sql_query = evaluate(model, tokenizer, nl_query, device)
    print(f"NL Query: {nl_query}")
    print(f"SQL Query: {sql_query}")
    
    # Execute on SQLite (assuming a test database)
    db_path = 'test.db'  # Create this with the schema
    results = execute_sql(db_path, sql_query)
    print(f"Results: {results}")