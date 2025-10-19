import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Categorical
import numpy as np
import matplotlib.pyplot as plt
from env_api import EnvParam
from utils import matdata_to_np, linear_annealing, exponential_annealing, _normalize
import os


class ActorNetwork(nn.Module):
    def __init__(self, state_dim, n_actions, fc1_dims=256, fc2_dims=256):
        super(ActorNetwork, self).__init__()
        self.fc1 = nn.Linear(state_dim, fc1_dims)
        self.fc2 = nn.Linear(fc1_dims, fc2_dims)
        self.logits_layer = nn.Linear(fc2_dims, n_actions)
        nn.init.kaiming_normal_(self.fc1.weight)
        nn.init.kaiming_normal_(self.fc2.weight)
        nn.init.kaiming_normal_(self.logits_layer.weight)

    def forward(self, state):
        x = F.relu(self.fc1(state))
        x = F.relu(self.fc2(x))
        logits = self.logits_layer(x)
        return logits



class CriticNetwork(nn.Module):
    def __init__(self, state_dim, fc1_dims=256, fc2_dims=256):
        super(CriticNetwork, self).__init__()
        self.fc1 = nn.Linear(state_dim, fc1_dims)
        self.fc2 = nn.Linear(fc1_dims, fc2_dims)
        self.q = nn.Linear(fc2_dims, 1)
        nn.init.kaiming_normal_(self.fc1.weight)
        nn.init.kaiming_normal_(self.fc2.weight)
        nn.init.kaiming_normal_(self.q.weight)

    def forward(self, state):
        x = F.relu(self.fc1(state))
        x = F.relu(self.fc2(x))
        return self.q(x)


class PPOAgent:
    def __init__(self, env, actor_alpha, critic_alpha, batch_size, shuffle_size, K_epochs, gamma, lambda_, clip,
                 entropy_coef, num_episodes, AdvCoef, norm_clip, log_writer, k_threshold):
        self.env = env
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        self.actor_alpha = actor_alpha
        self.critic_alpha = critic_alpha
        self.mask_distribution = self.env.mask_distribution()
        self.n_actions_vec = np.sum(self.mask_distribution == 1, axis=-1)

        # 创建 Critic
        self.Critic = CriticNetwork(state_dim=self.env.n_features).to(self.device)
        self.critic_optimizer = torch.optim.Adam(self.Critic.parameters(), lr=self.critic_alpha)

        # tune params
        self.tune_platform_list = list(range(self.env.platforms_num))
        self.whether_tune = False

        # 训练参数
        self.gamma = gamma
        self.eps_clip = clip
        self.K_epochs = K_epochs
        self.batch_size = batch_size
        self.shuffle_size = shuffle_size
        self.lambda_ = lambda_
        self.num_episodes = num_episodes
        self.AdvCoef = AdvCoef
        self.critic_norm_clip = norm_clip
        self.entropy_coef = entropy_coef
        self.k_threshold = k_threshold  # 即若一个窗只增加了 k_threshold 分
        self.log_writer = log_writer

        self.max_score = -1e8
        self.episode_data = []
        self.target_kl = 0.0001
        self.early_stop_flag = False
        self.argmax_switch = False
        self.print_flag = False
        self.global_step = 0
        self.entropy_coef_adapt_sum = 0.0
        self.case1 = False
        self.case2 = False
        self.case3 = False

        # 多策略网络（每个平台一个 actor）
        self.actor_networks = {}
        self.actor_optimizers = {}
        self.actor_entropy_coef = {}
        self.multi_actor2()

        # record log
        self.policy_loss_history = []
        self.value_loss_history = []
        self.total_loss_history = []
        self.entropy_loss_history = []

        self.global_norm_history = []
        self.Return_gap_history = []
        self.Score_history = []
        self.mean_advantage_history = []
        self.var_advantage_history = []
        self.advantage_history = []
        self.mean_ratios_history = []

        self.entropy_history = []
        self.z_critic_history = []
        self.z_entropy_history = []
        self.div_entropy_history = []
        self.score_k_history = []
        self.div_ratios_history = []

    def save_models(self, save_dir="saved_models"):

        os.makedirs(save_dir, exist_ok=True)

        # 保存 Critic
        torch.save(self.Critic.state_dict(), os.path.join(save_dir, "critic.pth"))

        # 保存每个平台对应的 Actor
        for i in range(self.env.platforms_num):
            actor = self.actor_networks[f"actor_{i}"]
            torch.save(actor.state_dict(), os.path.join(save_dir, f"actor_{i}.pth"))

        print("Models saved successfully.")
        # print("First actor layer weight:", self.actor_networks["actor_0"].fc1.weight.data[:1])

    def load_models(self, save_dir="saved_models"):
        # 加载 Critic
        self.Critic.load_state_dict(torch.load(os.path.join(save_dir, "critic.pth"), map_location=self.device))
        self.Critic.eval()

        # 加载各 Actor
        for i in range(self.env.platforms_num):
            actor = self.actor_networks[f"actor_{i}"]
            actor.load_state_dict(torch.load(os.path.join(save_dir, f"actor_{i}.pth"), map_location=self.device))
            actor.eval()

        print("Models loaded successfully.")

    def multi_actor2(self, fc1_dims=256, fc2_dims=256):
        for i, n_actions in enumerate(self.n_actions_vec):
            actor = ActorNetwork(
                state_dim=self.env.n_features,
                n_actions=n_actions,
                fc1_dims=fc1_dims,
                fc2_dims=fc2_dims
            ).to(self.device)

            self.actor_networks[f'actor_{i}'] = actor
            self.actor_optimizers[f'optimizer_{i}'] = torch.optim.Adam(actor.parameters(), lr=self.actor_alpha)
            self.actor_entropy_coef[f'entropy_coef_{i}'] = self.entropy_coef


    def multi_get_action(self, state, action_mask, platform_id):
        state = torch.tensor(state, dtype=torch.float32, device=self.device).unsqueeze(0)
        action_mask = torch.tensor(action_mask, dtype=torch.int32, device=self.device).unsqueeze(0)

        actor = self.actor_networks[f'actor_{platform_id}']
        logits = actor(state)
        value = self.Critic(state)

        logits_comp = self.complement_logits(logits, platform_id)
        unraveled_probs = F.softmax(logits_comp, dim=-1).squeeze(0)

        prob = self.masked_softmax(logits, action_mask, axis=-1)
        dist = Categorical(probs=prob)

        if not self.argmax_switch:
            action = dist.sample()
        else:
            # print(f'masked_probs: {np.array(prob.squeeze(0).detach().cpu())}')
            action = torch.argmax(prob, dim=-1)

        log_prob = dist.log_prob(action)

        n_actions = logits.shape[1]
        action_one_hot = F.one_hot(action, num_classes=n_actions).float()
        action_mask = action_mask.float() * (1 - action_one_hot)
        action_mask = action_mask.int().squeeze(0)

        return (
            action.squeeze(0).detach().cpu(),
            log_prob.squeeze(0).detach().cpu(),
            value.squeeze(0).item(),
            action_mask.detach().cpu(),
            unraveled_probs.detach().cpu()
        )
    def complement_logits(self, logits, platform_id):
        logits = logits.squeeze(0)
        if self.n_actions_vec[platform_id] != self.env.platforms_num:
            logits_ = np.full_like(self.mask_distribution[platform_id], -1e9, dtype=np.float32)
            logits_[self.mask_distribution[platform_id] == 1] = logits.detach().cpu().numpy()
            logits_ = torch.tensor(logits_, dtype=torch.float32, device=self.device).unsqueeze(0)
        else:
            logits_ = logits.unsqueeze(0)
        return logits_
    def id_action_judge(self, action, platform_id):
        action = action.clone()
        first_prohibition_place = np.where(self.mask_distribution[platform_id] == 0)[0][0] if len(np.where(self.mask_distribution[platform_id] == 0)[0]) > 0 else None
        judge_num = np.sum(self.mask_distribution[platform_id] == 0)

        # if self.mask_distribution[platform_id][action] == 0:
        if first_prohibition_place is not None and action >= first_prohibition_place and action + judge_num < self.env.enemy_num:
            action += judge_num

        return action

    def masked_greedy_policy(self, mask):
        mask = mask.cpu()
        valid_action = np.where(mask == 1)[0]
        # print(valid_action)
        return torch.tensor([np.random.choice(valid_action)], device='cuda:0')


    def masked_softmax(self, logits, mask, axis=-1):
        mask = mask.float()
        logits = torch.where(mask > 0, logits, torch.tensor(-1e9, device=logits.device, dtype=logits.dtype))
        probs = F.softmax(logits, dim=axis)
        probs = torch.clamp(probs, 1e-8, 1.0)
        return probs

    def compute_gae(self):
        rewards = [t['reward'] for t in self.episode_data]
        values = [t['value'] for t in self.episode_data]
        dones = [t['done'] for t in self.episode_data]

        n = len(rewards)
        advantages = np.zeros(n, dtype=np.float32)
        last_adv = 0

        for t in reversed(range(n)):
            if t == n - 1:
                next_value = 0
                next_non_terminal = 1.0 - dones[t]
            else:
                next_value = values[t + 1]
                next_non_terminal = 1.0 - dones[t]

            delta = rewards[t] + self.gamma * next_value * next_non_terminal - values[t]
            advantages[t] = delta + self.gamma * self.lambda_ * next_non_terminal * last_adv
            last_adv = advantages[t]

        returns = advantages + values
        mean_advantages = np.mean(advantages)
        advantages = (np.array(advantages) - np.mean(advantages)) / (np.std(advantages) + 1e-8) * self.AdvCoef
        self.mean_advantage_history.append(mean_advantages)
        return advantages, returns

    def transition(self, state, platform_id, next_state, action, mask, log_prob, value, reward, done):
        self.episode_data.append({
            'state': state,
            'platform_id': platform_id,
            'next_state': next_state,
            'action': action,
            'mask': mask,
            'log_prob': log_prob,
            'value': value,
            'reward': reward,
            'done': done
        })

    def clear_transition(self):
        self.episode_data = []

    def output_transition(self):
        batch_advantage, returns = self.compute_gae()

        # Select platform group
        platform_groups = {}

        for i, transition in enumerate(self.episode_data):
            platform_id = transition['platform_id']
            if platform_id not in platform_groups:
                platform_groups[platform_id] = {
                    'states': [],
                    'platform_ids': [],
                    'actions': [],
                    'masks': [],
                    'old_log_probs': [],
                    'advantages': [],
                    'returns': [],
                    'values': []
                }
            platform_groups[platform_id]['states'].append(transition['state'])
            platform_groups[platform_id]['actions'].append(transition['action'])
            platform_groups[platform_id]['masks'].append(transition['mask'])
            platform_groups[platform_id]['old_log_probs'].append(transition['log_prob'])
            platform_groups[platform_id]['advantages'].append(batch_advantage[i])
            platform_groups[platform_id]['returns'].append(returns[i])
            platform_groups[platform_id]['values'].append(transition['value'])

        if self.whether_tune:
            platform_groups = {self.tune_platform_list[0]:platform_groups[self.tune_platform_list[0]]}

        # convert to tensor
        for platform, group_sample in platform_groups.items():
            group_sample['states'] = torch.tensor(group_sample['states'], dtype=torch.float32, device=self.device)
            group_sample['actions'] = torch.tensor(group_sample['actions'], dtype=torch.int64, device=self.device)
            # group_sample['masks'] = torch.stack(group_sample['masks']).to(dtype=torch.int64, device=self.device)
            group_sample['masks'] = torch.tensor(group_sample['masks'], dtype=torch.int64, device=self.device)
            group_sample['old_log_probs'] = torch.tensor(group_sample['old_log_probs'], dtype=torch.float32, device=self.device)
            group_sample['advantages'] = torch.tensor(group_sample['advantages'], dtype=torch.float32, device=self.device)
            group_sample['returns'] = torch.tensor(group_sample['returns'], dtype=torch.float32, device=self.device)
            group_sample['values'] = torch.tensor(group_sample['values'], dtype=torch.float32, device=self.device)

            # print(f"{group_sample['states'].shape}, {group_sample['actions'].shape}, {group_sample['masks'].shape}, "
            #       f"{group_sample['old_log_probs'].shape}, {group_sample['advantages'].shape}, {group_sample['returns'].shape}, "
            #       f"{group_sample['values'].shape}")

        return platform_groups

    def learn(self):
        platform_groups = self.output_transition()

        for k in range(self.K_epochs):
            actor_loss, critic_loss, entropy_loss, kl_div, mean_ratios, entropy = self.train_step(platform_groups)
            self.collect_loss(actor_loss, critic_loss, entropy_loss, mean_ratios, entropy)
            # print(f'k = {k}, entropy = {entropy:.2f}')

        self.clear_transition()

    '''---------------------------------------------------------------------------------------------------------------------------------------'''

    def train_step(self, platform_groups):
        total_actor_loss = 0.0
        total_critic_loss = 0.0
        total_entropy_mean = 0.0
        total_ratios_mean = 0.0
        total_entropy_loss = 0.0
        entropy_coef_adapt_sum = 0.0

        # 动态更新学习率
        for i in range(self.env.platforms_num):
            for param_group in self.actor_optimizers[f'optimizer_{i}'].param_groups:
                param_group['lr'] = self.actor_alpha
        for param_group in self.critic_optimizer.param_groups:
            param_group['lr'] = self.critic_alpha

        for platform_id, group_samples in platform_groups.items():

            states = group_samples['states'].to(self.device)
            actions = group_samples['actions'].to(self.device)
            masks = group_samples['masks'].to(self.device)
            old_log_probs = group_samples['old_log_probs'].to(self.device)
            advantages = group_samples['advantages'].to(self.device)
            returns = group_samples['returns'].to(self.device)
            old_values = group_samples['values'].to(self.device)

            actor = self.actor_networks[f'actor_{platform_id}']
            actor_optimizer = self.actor_optimizers[f'optimizer_{platform_id}']
            # entropy_coef = self.actor_entropy_coef[f'entropy_coef_{platform_id}']

            # ======== 计算 logits、probs、分布、log_probs ========
            logits = actor(states)
            probs = self.masked_softmax(logits, masks)
            dist = Categorical(probs=probs)
            new_log_probs = dist.log_prob(actions)

            # ======== Critic 计算值函数预测 ========
            values = self.Critic(states).squeeze(-1)

            # ======== PPO Clip Loss ========
            ratios = torch.exp(new_log_probs - old_log_probs)
            surr1 = ratios * advantages
            surr2 = torch.clamp(ratios, 1 - self.eps_clip, 1 + self.eps_clip) * advantages
            policy_loss = -torch.mean(torch.min(surr1, surr2))

            # ======== KL Divergence & Mean Ratios ========
            kl_div = torch.mean(old_log_probs - new_log_probs)
            entropy_coef = self.adaptive_entropy_coef(KL=kl_div, KL_target=0.025)
            self.entropy_coef_adapt_sum += entropy_coef
            total_ratios_mean += torch.mean(ratios)

            # ======== Value Loss ========
            value_loss = 0.5 * F.mse_loss(values, returns)

            # ======== Entropy & Entropy Loss ========
            entropy = dist.entropy()
            entropy_mean = torch.mean(entropy)
            # entropy_loss = -entropy_coef * entropy_mean
            entropy_loss = -self.entropy_coef * entropy_mean
            total_entropy_mean += entropy_mean
            total_entropy_loss += entropy_loss

            # ======== Final Loss ========
            actor_loss = policy_loss + entropy_loss
            critic_loss = value_loss
            total_actor_loss += actor_loss
            total_critic_loss += critic_loss

            # ======== Actor 更新 ========
            actor_optimizer.zero_grad()
            actor_loss.backward()
            actor_optimizer.step()

        # for platform_id in range(self.env.platforms_num):
        #     actor_optimizer = self.actor_optimizers[f'optimizer_{platform_id}']
        #     actor_optimizer.zero_grad()
        #     total_actor_loss.backward()
        #     actor_optimizer.step()

        # ======== Critic 更新 ========
        self.critic_optimizer.zero_grad()
        total_critic_loss.backward()
        self.critic_optimizer.step()

        # ======== 整理 return  ========
        total_actor_loss = total_actor_loss / self.env.platforms_num
        total_critic_loss = total_critic_loss / self.env.platforms_num
        total_entropy_mean = total_entropy_mean / self.env.platforms_num
        total_ratios_mean = total_ratios_mean / self.env.platforms_num
        total_entropy_loss = total_entropy_loss / self.env.platforms_num

        return (
            total_actor_loss.item(),
            total_critic_loss.item(),
            total_entropy_loss.item(),
            kl_div.item(),
            total_ratios_mean.item(),
            total_entropy_mean.item()
        )

    '''---------------------------------------------------------------------------------------------------------------------------------------'''

    def collect_loss(self, actor_loss, critic_loss, entropy_loss, mean_ratios, entropy):
        # 将 tensor 转为标量，确保日志兼容
        actor_loss = float(actor_loss)
        critic_loss = float(critic_loss)
        entropy_loss = float(entropy_loss)
        mean_ratios = float(mean_ratios)
        entropy = float(entropy)

        # 保存到历史记录
        self.policy_loss_history.append(actor_loss)
        self.value_loss_history.append(critic_loss)
        self.entropy_loss_history.append(entropy_loss)
        self.mean_ratios_history.append(mean_ratios)
        self.entropy_history.append(entropy)

        # 写入 TensorBoard
        if self.log_writer:
            from torch.utils.tensorboard import SummaryWriter
            writer: SummaryWriter = self.log_writer
            writer.add_scalar("Actor_loss/Policy_loss", actor_loss, self.global_step)
            writer.add_scalar("Critic_loss/value_loss", critic_loss, self.global_step)
            writer.add_scalar("Actor_loss/Entropy_loss", entropy_loss, self.global_step)
            writer.add_scalar("Ratios/mean_ratios", mean_ratios, self.global_step)
            writer.add_scalar("Ratios/entropy", entropy, self.global_step)

        self.global_step += 1

    def plot_learning_curve(self, x, scores, saved_dir=None):
        plt.figure()
        running_avg = np.zeros(len(scores))
        for i in range(len(running_avg)):
            running_avg[i] = np.mean(scores[max(0, i - 100):(i + 1)])
        plt.plot(x, running_avg)
        plt.grid(True)
        plt.title('Running average of previous 100 scores')
        if saved_dir is None:
            plt.show()
            print('score curve is not saved')
        else:
            filename = os.path.join(saved_dir, 'score_curve.png')
            plt.savefig(filename)
            print('loop_plots has been saved')

    def plot_loss_curve(self, length, saved_dir=None):
        x = np.linspace(0, length, len(self.policy_loss_history))
        plt.figure()
        num_sub = 3
        plt.subplot(num_sub, 1, 1)
        plt.plot(x, self.policy_loss_history, label='Actor loss', color='orange')
        plt.legend()
        plt.subplot(num_sub, 1, 2)
        plt.plot(x, self.value_loss_history, label='Critic loss', color='green')
        plt.legend()
        plt.subplot(num_sub, 1, 3)
        plt.plot(x, self.entropy_history, label='Entropy', color='red')
        plt.legend()
        if saved_dir is None:
            plt.show()
            print('loss curve is not saved')
        else:
            filename = os.path.join(saved_dir, 'loss_curve.png')
            plt.savefig(filename)
            print('loop_plots has been saved')

    def plot_mean_ratios(self, length):
        # Plot mean ratios
        rx = np.linspace(0, length, len(self.mean_ratios_history))
        plt.figure()
        plt.plot(rx, self.mean_ratios_history)
        plt.title('mean ratios curve')
        plt.show()
        # plt.savefig('loop_plots/mean ratios.png')

    def plot_advantages_curve(self, length):
        x = np.linspace(0, length, len(self.mean_advantage_history))
        plt.plot(x, self.mean_advantage_history)
        plt.title('mean advantages curve')
        plt.show()

    def plot_z_score_curve(self, length):
        x = np.linspace(0, length, len(self.z_critic_history))
        plt.figure()
        plt.subplot(4, 1, 1)
        plt.plot(x, self.z_critic_history, label='critic')
        plt.title('z_score')
        plt.legend()
        plt.subplot(4, 1, 2)
        plt.plot(x, self.z_entropy_history, label='entropy')
        plt.legend()
        plt.subplot(4, 1, 3)
        plt.plot(x, self.div_ratios_history, label='div ratios')
        plt.legend()
        plt.subplot(4, 1, 4)
        plt.plot(x, self.score_k_history, label='score k')
        plt.plot(x, self.k_threshold / 1000 * np.ones((len(x),)))
        plt.legend()
        plt.show()

    '''---------------------------------------------------------------------------------------------------------------------------------------'''

    def adaptive_entropy_coef(self, KL, KL_target, min_coef=0.01, max_coef=0.2):
        """
        基于Sigmoid函数的自适应熵系数调整
        :param KL: 当前KL散度
        :param KL_target: 目标KL散度
        :param min_coef: 最小熵系数
        :param max_coef: 最大熵系数
        :return: 自适应熵系数
        """
        # 计算KL相对偏差
        ratio = (KL - KL_target) / KL_target

        # Sigmoid响应函数
        response = 1 / (1 + torch.exp(-10 * ratio))

        # 映射到熵系数范围
        return min_coef + (max_coef - min_coef) * response

    def check_critic_accuracy(self, vlist, rlist):
        ideal_value_list = []
        for i in reversed(range(len(vlist))):
            if i == len(vlist) - 1:
                next_value = 0
            else:
                next_value = vlist[i + 1]
            ideal_value = rlist[i] + self.gamma * next_value
            ideal_value_list.insert(i, ideal_value)
        return np.array(vlist) - np.array(ideal_value_list)

    '''---------------------------------------------------------------------------------------------------------------------------------------'''
    def tune_load_models(self, platform_id,  save_dir="saved_models"):
        # 加载 Critic
        self.Critic.load_state_dict(torch.load(os.path.join(save_dir, "critic.pth"), map_location=self.device))
        self.Critic.eval()

        # 加载各 Actor
        platform_list = list(range(self.env.platforms_num))
        del platform_list[platform_id]
        for i in platform_list:
            actor = self.actor_networks[f"actor_{i}"]
            actor.load_state_dict(torch.load(os.path.join(save_dir, f"actor_{i}.pth"), map_location=self.device))
            actor.eval()

        print(f"Models loaded successfully except {platform_id}.")


if __name__ == '__main__':
    shuffle_size = 20
    batch_size = 5
    K_epochs = 4
    entropy_coef_init = 0.01
    advantage_coef = 1
    clr = 3e-5
    alr = 3e-5

    learn_iters = 0
    episodes_num = 10
    cst = 0
    score_hist = []
    file_path = r"D:\pycharm_projects\RF_learning\MEGA\MEGA\MEHA\MEHA\m1.mat"
    # file_path = r"MEGA_mat.mat"
    mtn = matdata_to_np(file_path)
    env = EnvParam(mtn)
    agent = PPOAgent(env=env, actor_alpha=alr, critic_alpha=clr, batch_size=batch_size,
                     shuffle_size=shuffle_size, K_epochs=K_epochs, gamma=0.99, lambda_=0.95,
                     clip=0.2, entropy_coef=entropy_coef_init, num_episodes=episodes_num,
                     AdvCoef=advantage_coef, norm_clip=0.5)

    print(agent.init_action_mask())
    agent.test(whether_argmax=True)