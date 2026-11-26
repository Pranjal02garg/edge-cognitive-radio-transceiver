"""
Unit 2: Model Optimization Techniques for Edge AI / TinyML
Implements:
1. Weight Pruning (L1 Unstructured Pruning for weight sparsity)
2. Post-Training Quantization (Dynamic INT8 Quantization)
3. Knowledge Distillation (Teacher -> Student training)
"""

import os
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.nn.utils.prune as prune

class DistillationLoss(nn.Module):
    """
    Knowledge Distillation Loss combining Cross-Entropy with Soft Teacher Logits.
    L_KD = alpha * T^2 * KL_Div(softmax(student/T), softmax(teacher/T)) + (1 - alpha) * CE(student, y)
    """
    def __init__(self, temperature=3.0, alpha=0.7):
        super(DistillationLoss, self).__init__()
        self.temperature = temperature
        self.alpha = alpha
        self.ce_loss = nn.CrossEntropyLoss()
        self.kl_loss = nn.KLDivLoss(reduction="batchmean")

    def forward(self, student_logits, teacher_logits, labels):
        soft_student = F.log_softmax(student_logits / self.temperature, dim=1)
        soft_teacher = F.softmax(teacher_logits / self.temperature, dim=1)
        
        kd = self.kl_loss(soft_student, soft_teacher) * (self.temperature ** 2)
        ce = self.ce_loss(student_logits, labels)
        return self.alpha * kd + (1.0 - self.alpha) * ce

def apply_weight_pruning(model, amount=0.40):
    """
    Applies L1-unstructured pruning to remove `amount` percentage of smallest weights
    from all Conv1d and Linear layers.
    """
    cloned_model = type(model)()
    cloned_model.load_state_dict(model.state_dict())
    
    for name, module in cloned_model.named_modules():
        if isinstance(module, (nn.Conv1d, nn.Linear)):
            prune.l1_unstructured(module, name="weight", amount=amount)
            prune.remove(module, "weight") # Make permanent
            
    print(f"[Unit 2] Applied {int(amount*100)}% L1 Weight Pruning across convolutional and dense layers.")
    return cloned_model

def apply_dynamic_int8_quantization(model):
    """
    Applies Post-Training Dynamic INT8 Quantization.
    Converts Linear layer weights to 8-bit integers, reducing memory footprint and compute.
    Supports QNNPACK for ARM/Cortex/Apple Silicon or falls back gracefully.
    """
    if "qnnpack" in torch.backends.quantized.supported_engines:
        torch.backends.quantized.engine = "qnnpack"
    try:
        quantized_model = torch.ao.quantization.quantize_dynamic(
            model,
            {nn.Linear},
            dtype=torch.qint8
        )
        print("[Unit 2] Successfully generated PyTorch INT8 Quantized model via QNNPACK.")
        return quantized_model
    except Exception as e:
        print(f"[Unit 2] Falling back to Simulated INT8 Quantization: {e}")
        # Custom Simulated Post-Training Quantization (Affine INT8)
        class QuantizedTinyModel(nn.Module):
            def __init__(self, base_model):
                super().__init__()
                self.base_model = type(base_model)()
                self.base_model.load_state_dict(base_model.state_dict())
                self.quantized_weights = {}
                self.scales = {}
                for name, param in self.base_model.named_parameters():
                    data = param.detach()
                    max_val = torch.max(torch.abs(data))
                    scale = max_val / 127.0 if max_val > 0 else 1.0
                    q_data = torch.clamp(torch.round(data / scale), -128, 127).to(torch.int8)
                    self.quantized_weights[name] = q_data
                    self.scales[name] = scale
                    # Dequantize for forward pass simulation
                    param.data = (q_data.to(torch.float32) * scale)
                    
            def forward(self, x):
                return self.base_model(x)
                
        q_model = QuantizedTinyModel(model)
        print("[Unit 2] Simulated INT8 Quantized weights generated successfully.")
        return q_model

def train_with_knowledge_distillation(teacher_model, student_model, dataloader, epochs=10, lr=1e-3, device="cpu"):
    """
    Distills knowledge from large teacher model into the lightweight student model.
    """
    teacher_model.eval()
    student_model.train()
    
    criterion = DistillationLoss(temperature=3.0, alpha=0.6)
    optimizer = torch.optim.Adam(student_model.parameters(), lr=lr)
    
    print(f"[Unit 2] Distilling knowledge into TinyML student for {epochs} epochs...")
    for epoch in range(1, epochs + 1):
        running_loss = 0.0
        total = 0
        for inputs, labels in dataloader:
            inputs, labels = inputs.to(device), labels.to(device)
            optimizer.zero_grad()
            
            with torch.no_grad():
                teacher_logits = teacher_model(inputs)
                
            student_logits = student_model(inputs)
            loss = criterion(student_logits, teacher_logits, labels)
            loss.backward()
            optimizer.step()
            
            running_loss += loss.item() * inputs.size(0)
            total += labels.size(0)
            
        if epoch % 5 == 0 or epoch == epochs:
            print(f"Distillation Epoch {epoch:2d}/{epochs:2d} | Loss: {running_loss/total:.4f}")
            
    return student_model
