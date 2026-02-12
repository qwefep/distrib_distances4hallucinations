import torch  # noqa: D100
import torch.nn.functional as F
from tqdm import tqdm


def train_epoch(model, optimizer, data_loader, device):  # noqa: D103
    model.train()
    total_loss = 0
    correct, count = 0, 0
    for batch in data_loader:
        optimizer.zero_grad()
        input_ids = batch["hidden"].to(device)
        attention_mask = batch["attention_mask"].to(device)
        topological_features = batch["topological_features"].to(device)
        labels = batch["target"].to(device)

        logits = model(input_ids, topological_features, attention_mask=attention_mask)
        loss = F.cross_entropy(logits, labels)

        loss.backward()
        optimizer.step()

        total_loss += loss.item()
        correct += (labels == logits.argmax(dim=1)).int().sum().item()
        count += len(labels)

    avg_loss = total_loss / len(data_loader)
    accuracy = correct / count

    return avg_loss, accuracy


def valid_epoch(model, data_loader, device):  # noqa: D103
    with torch.no_grad():
        model.eval()
        valid_loss = 0
        correct, count = 0, 0
        for batch in data_loader:
            input_ids = batch["hidden"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            topological_features = batch["topological_features"].to(device)
            labels = batch["target"].to(device)

            logits = model(
                input_ids, topological_features, attention_mask=attention_mask
            )
            loss = F.cross_entropy(logits, labels)

            valid_loss += loss.item()
            correct += (labels == logits.argmax(dim=1)).int().sum().item()
            count += len(labels)

        avg_loss = valid_loss / len(data_loader)
        accuracy = correct / count

    return avg_loss, accuracy


def train_model(  # noqa: D103
    model, optimizer, data_loaders, num_epochs, device, save_path="best_model.pth"
):
    loss_history = {"Train": [], "Valid": []}
    accuracy_history = {"Train": [], "Valid": []}

    model.to(device)

    best_accuracy = 0

    pbar = tqdm(total=num_epochs, position=0, leave=True)
    for epoch in range(num_epochs):
        train_loss, train_accuracy = train_epoch(
            model, optimizer, data_loaders["Train"], device
        )
        valid_loss, valid_accuracy = valid_epoch(model, data_loaders["Valid"], device)

        pbar.set_description(
            f"Epoch {epoch + 1}/{num_epochs} - "
            f"Train Loss: {train_loss:.4f}, Train Accuracy: {train_accuracy:.4f}, "
            f"Valid Loss: {valid_loss:.4f}, Valid Accuracy: {valid_accuracy:.4f}"
        )

        loss_history["Train"].append(train_loss)
        accuracy_history["Train"].append(train_accuracy)

        loss_history["Valid"].append(valid_loss)
        accuracy_history["Valid"].append(valid_accuracy)

        if valid_accuracy > best_accuracy:
            best_accuracy = valid_accuracy
            torch.save(model.state_dict(), save_path)

        pbar.update(1)  # Update tqdm progress bar

    model.load_state_dict(torch.load(save_path, weights_only=False))

    return model, loss_history, accuracy_history
