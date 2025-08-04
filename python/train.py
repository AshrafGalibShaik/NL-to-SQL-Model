import torch
import torch.nn as nn
import torch.optim as optim
import json
from tokenizer import Tokenizer
import random

class Seq2Seq(nn.Module):
    def __init__(self, input_vocab_size, output_vocab_size, hidden_size, embed_size=128):
        super(Seq2Seq, self).__init__()
        self.embed_size = embed_size
        self.hidden_size = hidden_size
        self.encoder_embedding = nn.Embedding(input_vocab_size, embed_size)
        self.decoder_embedding = nn.Embedding(output_vocab_size, embed_size)
        self.encoder = nn.LSTM(embed_size, hidden_size, batch_first=True)
        self.decoder = nn.LSTM(embed_size, hidden_size, batch_first=True)
        self.fc = nn.Linear(hidden_size, output_vocab_size)
    
    def forward(self, src, tgt, teacher_forcing_ratio=0.5):
        batch_size = src.size(0)
        tgt_len = tgt.size(1)
        
        # Encode
        src_embedded = self.encoder_embedding(src)
        _, (hidden, cell) = self.encoder(src_embedded)
        
        # Decode
        outputs = torch.zeros(batch_size, tgt_len, self.fc.out_features).to(src.device)
        input = torch.tensor([1] * batch_size).to(src.device)  # <SOS>
        for t in range(tgt_len):
            input_embedded = self.decoder_embedding(input).unsqueeze(1)
            output, (hidden, cell) = self.decoder(input_embedded, (hidden, cell))
            output = self.fc(output.squeeze(1))
            outputs[:, t, :] = output
            teacher_force = random.random() < teacher_forcing_ratio
            input = tgt[:, t] if teacher_force and t < tgt_len-1 else output.argmax(1)
        
        return outputs

# Training function
def train(model, data, tokenizer, epochs=50, batch_size=2, lr=0.001):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = model.to(device)
    optimizer = optim.Adam(model.parameters(), lr=lr)
    criterion = nn.CrossEntropyLoss(ignore_index=0)  # Ignore <PAD>
    
    for epoch in range(epochs):
        model.train()
        total_loss = 0
        random.shuffle(data)
        
        for i in range(0, len(data), batch_size):
            batch = data[i:i+batch_size]
            src = [tokenizer.tokenize_nl(item['question']) + [2] for item in batch]  # <EOS>
            tgt = [tokenizer.tokenize_sql(item['query']) + [2] for item in batch]   # <EOS>
            
            # Pad sequences
            src_max_len = max(len(s) for s in src)
            tgt_max_len = max(len(t) for t in tgt)
            src_padded = torch.tensor([s + [0]*(src_max_len-len(s)) for s in src]).to(device)
            tgt_padded = torch.tensor([t + [0]*(tgt_max_len-len(t)) for t in tgt]).to(device)
            
            optimizer.zero_grad()
            output = model(src_padded, tgt_padded)
            output = output.view(-1, output.size(-1))
            tgt_padded = tgt_padded.view(-1)
            loss = criterion(output, tgt_padded)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
        
        print(f'Epoch {epoch+1}/{epochs}, Loss: {total_loss / (len(data)/batch_size):.4f}')
    
    # Save model
    torch.save(model.state_dict(), 'nl2sql_model.pth')

if __name__ == '__main__':
    # Load dataset
    with open('../data/dataset.json', 'r') as f:
        data = json.load(f)
    
    # Initialize tokenizer
    tokenizer = Tokenizer('../data/dataset.json')
    
    # Initialize model
    model = Seq2Seq(
        input_vocab_size=len(tokenizer.word2idx),
        output_vocab_size=len(tokenizer.sql_word2idx),
        hidden_size=256,
        embed_size=128
    )
    
    # Train
    train(model, data, tokenizer, epochs=50)