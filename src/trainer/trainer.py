# -*- coding: utf-8 -*-
import torch
from pathlib import Path
import time
from tqdm import tqdm
import json
from torch.utils.tensorboard import SummaryWriter
# 从项目根目录导入，无需额外路径设置
from src.utils.metrics import compute_metrics
from src.utils.visualization import visualize_prediction, plot_training_history


class Trainer:
    def __init__(self, model, train_loader, val_loader, test_loader, criterion, optimizer, scheduler, device, save_dir, model_name, accumulation_steps: int = 1, summary_dir=None):
        self.model = model
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.test_loader = test_loader
        self.criterion = criterion
        self.optimizer = optimizer
        self.scheduler = scheduler
        self.device = device
        self.save_dir = Path(save_dir)
        self.model_name = model_name
        self.accumulation_steps = max(1, int(accumulation_steps))

        # 创建必要的目录
        self.save_dir.mkdir(parents=True, exist_ok=True)
        (self.save_dir / 'checkpoints').mkdir(exist_ok=True)
        (self.save_dir / 'visualizations').mkdir(exist_ok=True)

        # TensorBoard日志目录（独立配置）
        if summary_dir is not None:
            self.summary_dir = Path(summary_dir)
        else:
            # 如果没有指定，使用save_dir下的summary（向后兼容）
            self.summary_dir = self.save_dir / 'summary'

        self.summary_dir.mkdir(parents=True, exist_ok=True)

        # 初始化TensorBoard writer
        self.writer = SummaryWriter(log_dir=str(self.summary_dir))
        print(f"TensorBoard日志目录: {self.summary_dir}")

        self.history = {
            'train_loss': [], 'val_loss': [], 'train_mae': [], 'val_mae': [],
            'train_corr': [], 'val_corr': [], 'lr': []
        }
        self.best_val_loss = float('inf')
        self.start_epoch = 0

    def train_epoch(self, epoch):
        self.model.train()
        total_loss = 0
        all_metrics = {'mse': 0, 'mae': 0, 'corr': 0}
        pbar = tqdm(self.train_loader, desc=f'Epoch {epoch+1} [Train]')

        accumulation_steps = self.accumulation_steps
        self.optimizer.zero_grad(set_to_none=True)

        last_batch_idx = -1
        for batch_idx, (inputs, targets) in enumerate(pbar):
            last_batch_idx = batch_idx
            inputs, targets = inputs.to(self.device), targets.to(self.device)

            outputs = self.model(inputs)
            loss = self.criterion(outputs, targets)
            (loss / accumulation_steps).backward()

            if (batch_idx + 1) % accumulation_steps == 0:
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
                self.optimizer.step()
                self.optimizer.zero_grad(set_to_none=True)

            total_loss += loss.item()
            metrics = compute_metrics(outputs, targets)
            for key in all_metrics:
                all_metrics[key] += metrics[key]
            pbar.set_postfix({'loss': f'{loss.item():.4f}', 'mae': f'{metrics["mae"]:.4f}'})

        # 处理最后不满 accumulation_steps 的梯度
        if last_batch_idx >= 0 and (last_batch_idx + 1) % accumulation_steps != 0:
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
            self.optimizer.step()
            self.optimizer.zero_grad(set_to_none=True)

        avg_loss = total_loss / len(self.train_loader)
        avg_metrics = {k: v / len(self.train_loader) for k, v in all_metrics.items()}
        return avg_loss, avg_metrics

    def validate(self, epoch, dataloader, phase='Val'):
        self.model.eval()
        total_loss = 0
        all_metrics = {'mse': 0, 'mae': 0, 'corr': 0}
        save_samples = (epoch % 5 == 0)
        sample_saved = False
        with torch.no_grad():
            pbar = tqdm(dataloader, desc=f'Epoch {epoch+1} [{phase}]')
            for batch_idx, (inputs, targets) in enumerate(pbar):
                inputs, targets = inputs.to(self.device), targets.to(self.device)
                outputs = self.model(inputs)
                loss = self.criterion(outputs, targets)
                total_loss += loss.item()
                metrics = compute_metrics(outputs, targets)
                for key in all_metrics:
                    all_metrics[key] += metrics[key]
                if save_samples and not sample_saved and batch_idx == 0:
                    save_path = self.save_dir / 'visualizations' / f'{phase.lower()}_epoch_{epoch+1}.png'
                    visualize_prediction(inputs, targets, outputs, str(save_path))
                    sample_saved = True
                pbar.set_postfix({'loss': f'{loss.item():.4f}', 'mae': f'{metrics["mae"]:.4f}'})

        avg_loss = total_loss / len(dataloader)
        avg_metrics = {k: v / len(dataloader) for k, v in all_metrics.items()}
        return avg_loss, avg_metrics

    def train(self, epochs, early_stop_patience=10):
        print(f"\n开始训练 {self.model_name}")
        print(f"设备: {self.device}")
        print(f"训练批次数: {len(self.train_loader)}")
        print(f"验证批次数: {len(self.val_loader)}")
        print(f"总 epochs: {epochs}\n")

        patience_counter = 0
        start_time = time.time()

        for epoch in range(self.start_epoch, epochs):
            epoch_start = time.time()

            # 训练和验证
            train_loss, train_metrics = self.train_epoch(epoch)
            val_loss, val_metrics = self.validate(epoch, self.val_loader, 'Val')

            # 学习率调度
            if isinstance(self.scheduler, torch.optim.lr_scheduler.ReduceLROnPlateau):
                self.scheduler.step(val_loss)
            else:
                self.scheduler.step()

            # 记录历史
            self.history['train_loss'].append(train_loss)
            self.history['val_loss'].append(val_loss)
            self.history['train_mae'].append(train_metrics['mae'])
            self.history['val_mae'].append(val_metrics['mae'])
            self.history['train_corr'].append(train_metrics['corr'])
            self.history['val_corr'].append(val_metrics['corr'])
            current_lr = self.optimizer.param_groups[0]['lr']
            self.history['lr'].append(current_lr)

            # 写入TensorBoard
            self.writer.add_scalar('Loss/train', train_loss, epoch)
            self.writer.add_scalar('Loss/val', val_loss, epoch)
            self.writer.add_scalar('MAE/train', train_metrics['mae'], epoch)
            self.writer.add_scalar('MAE/val', val_metrics['mae'], epoch)
            self.writer.add_scalar('MSE/train', train_metrics['mse'], epoch)
            self.writer.add_scalar('MSE/val', val_metrics['mse'], epoch)
            self.writer.add_scalar('Correlation/train', train_metrics['corr'], epoch)
            self.writer.add_scalar('Correlation/val', val_metrics['corr'], epoch)
            self.writer.add_scalar('Learning_Rate', current_lr, epoch)

            epoch_time = time.time() - epoch_start
            print(f"\nEpoch {epoch+1}/{epochs} - {epoch_time:.1f}s")
            print(f"Train Loss: {train_loss:.4f}, MAE: {train_metrics['mae']:.4f}, Corr: {train_metrics['corr']:.4f}")
            print(f"Val   Loss: {val_loss:.4f}, MAE: {val_metrics['mae']:.4f}, Corr: {val_metrics['corr']:.4f}")
            print(f"LR: {current_lr:.2e}")

            # 保存最佳模型
            if val_loss < self.best_val_loss:
                self.best_val_loss = val_loss
                patience_counter = 0
                self.save_checkpoint(epoch, 'best')
                print(f"✓ 保存最佳模型 (Val Loss: {val_loss:.4f})")
            else:
                patience_counter += 1

            # 定期保存检查点
            if (epoch + 1) % 10 == 0:
                self.save_checkpoint(epoch, f'epoch_{epoch+1}')

            # 早停检查
            if patience_counter >= early_stop_patience:
                print(f"\n早停触发！验证损失已经 {early_stop_patience} 个 epoch 没有改善。")
                break

            print("-" * 80)

        total_time = time.time() - start_time
        print(f"\n训练完成！总用时: {total_time/60:.1f} 分钟")

        # 保存历史和绘制曲线
        self.save_history()
        plot_path = self.save_dir / 'training_history.png'
        plot_training_history(self.history, str(plot_path))
        print(f"训练曲线已保存到: {plot_path}")

        # 测试集评估
        print("\n在测试集上评估...")
        self.load_checkpoint('best')
        test_loss, test_metrics = self.validate(epochs-1, self.test_loader, 'Test')

        # 写入测试结果到TensorBoard
        self.writer.add_hparams(
            {'lr': self.history['lr'][0], 'batch_size': self.train_loader.batch_size},
            {'hparam/test_loss': test_loss, 'hparam/test_mae': test_metrics['mae'],
             'hparam/test_corr': test_metrics['corr']}
        )

        print(f"\n测试集结果:")
        print(f"Loss: {test_loss:.4f}")
        print(f"MAE: {test_metrics['mae']:.4f}")
        print(f"MSE: {test_metrics['mse']:.4f}")
        print(f"Correlation: {test_metrics['corr']:.4f}")

        test_results = {
            'test_loss': test_loss,
            'test_mae': test_metrics['mae'],
            'test_mse': test_metrics['mse'],
            'test_corr': test_metrics['corr']
        }
        with open(self.save_dir / 'test_results.json', 'w') as f:
            json.dump(test_results, f, indent=4)

        # 关闭TensorBoard writer
        self.writer.close()
        print(f"\nTensorBoard日志已保存，可使用以下命令查看:")
        print(f"tensorboard --logdir={self.summary_dir}")

        return self.history

    def save_checkpoint(self, epoch, name):
        checkpoint = {
            'epoch': epoch,
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'scheduler_state_dict': self.scheduler.state_dict(),
            'best_val_loss': self.best_val_loss,
            'history': self.history
        }
        save_path = self.save_dir / 'checkpoints' / f'{name}.pth'
        torch.save(checkpoint, save_path)

    def load_checkpoint(self, name):
        load_path = self.save_dir / 'checkpoints' / f'{name}.pth'
        if not load_path.exists():
            print(f"检查点不存在: {load_path}")
            return
        checkpoint = torch.load(load_path, map_location=self.device)
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        self.scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
        self.best_val_loss = checkpoint['best_val_loss']
        self.history = checkpoint['history']
        self.start_epoch = checkpoint['epoch'] + 1
        print(f"已加载检查点: {load_path}")

    def save_history(self):
        history_path = self.save_dir / 'history.json'
        with open(history_path, 'w') as f:
            json.dump(self.history, f, indent=4)