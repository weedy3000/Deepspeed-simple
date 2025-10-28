import torch
import torch.nn as nn
import deepspeed

# Define a simple model
class SimpleModel(nn.Module):
    def __init__(self):
        super(SimpleModel, self).__init__()
        self.fc = nn.Linear(10, 1)

    def forward(self, x):
        return self.fc(x)

# Initialize model, optimizer, and loss function
model = SimpleModel()

# Move the model to the GPU if available
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model.to(device)

parameters = filter(lambda p: p.requires_grad, model.parameters())
optimizer = torch.optim.Adam(parameters, lr=0.001)
criterion = nn.MSELoss()

# Define DeepSpeed configuration
deepspeed_config = {
    "train_batch_size": 16,
    "optimizer": {
        "type": "Adam",
        "params": {
            "lr": 0.0001
        }
    },
    "fp16": {
        "enabled": False
    }
}

# Initialize DeepSpeed engine
model, optimizer, _, _ = deepspeed.initialize(
    model=model,
    optimizer=optimizer,
    model_parameters=parameters,
    config_params=deepspeed_config
)

# Simulate training data
inputs = torch.randn(512, 10).to(device)  # Move inputs to the same device as the model
labels = torch.randn(512, 1).to(device)   # Move labels to the same device as the model

# Training loop
for i in range(10):
    outputs = model(inputs)
    loss = criterion(outputs, labels)
    model.backward(loss)
    model.step()
    print(f"Step {i}, Loss: {loss.item()}")