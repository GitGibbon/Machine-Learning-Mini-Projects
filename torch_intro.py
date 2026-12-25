import torch
tense1_0 = torch.tensor([1.0, 2.0, 3.0])
tense64_0 = tense1_0.to(torch.float64)
print(tense64_0.dtype)
tense1 = torch.tensor([1, 2, 3])
tense64 = tense1.to(torch.float32)
print(tense64.dtype)

##2d tensor
tense2d = torch.tensor([[1,2],[3,4]])
print(tense2d.shape)
print(tense2d.dtype)