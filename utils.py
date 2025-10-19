import pandas as pd
import scipy.io as io
import numpy as np
import datetime
import os
# from sklearn.metrics.pairwise import cosine_similarity
import matplotlib.pyplot as plt

class matdata_to_np:
    def __init__(self, file_path):
        self.file_path = file_path


    def _import_mat_data(self, name):
        mat_data = io.loadmat(self.file_path)
        data = mat_data[name]
        return data

    def test_2_lim(self):
        mat = io.loadmat(self.file_path)
        l1 = mat['l1'].item()
        l2 = mat['l2'].item()
        l3 = mat['l3'].item()
        l4 = mat['l4'].item()
        l5 = mat['l5'].item()
        return [l1, l2, l3, l4, l5]

    def _import_lim(self):
        if self.file_path != r"D:\pycharm_projects\RF_learning\MEGA\MEGA\MEHA\MEHA\m2.mat":  # except Test 1-2
            lim = pd.DataFrame(np.squeeze(self._import_mat_data('lim')))[0].values
            print(f'{self.file_path[-12:]}')
        else:
            lim = pd.DataFrame(np.squeeze(self._import_mat_data('L')))[0].values
            print('m2.mat')
        return lim

def sort_descend(a):
    idx = np.argsort(a)[::-1]
    flag = 0
    idx_stt = 0
    idx_end = 0
    for i in range(len(a)):
        if i == len(a) - 1:
            if flag == 1:
                idx_end = i
                idx[idx_stt: idx_end + 1] = list(reversed(idx[idx_stt: idx_end + 1]))
                idx_stt = 0
                idx_end = 0
                flag = 0
        else:
            if a[idx[i]] == a[idx[i + 1]]:
                if flag == 0:
                    idx_stt = i
                flag = 1
            if a[idx[i]] != a[idx[i + 1]]:
                if flag == 1:
                    idx_end = i
                    idx[idx_stt: idx_end + 1] = list(reversed(idx[idx_stt: idx_end + 1]))
                    idx_stt = 0
                    idx_end = 0
                    flag = 0
    return idx

def _normalize(x):
    """x is a list or np array"""
    return (x - np.mean(x)) / (np.std(x) + 1e-8)
def linear_annealing(step, param_initial, param_final, max_steps):
    if step <= max_steps:
        param = param_initial + (param_final - param_initial) * (step - 0) / max_steps
    else:
        param = param_final
    return param

def linear_annealing_after_exploration(start_iter, end_iter, param_init, param_final, current_iter):
    iters = end_iter - start_iter
    if current_iter < start_iter:
        return param_init
    else:
        return param_init + (param_final - param_init) * (current_iter - start_iter) / iters
def annealing_based_on_score(score_hist, iter, start_iter, param_init):
    if iter > start_iter:
        current_score_mean = np.mean(score_hist[-500:])
        last_score_mean = np.mean(score_hist[-1000: -500])

        s_ratio = abs(current_score_mean - last_score_mean) / current_score_mean

        if s_ratio < 0.92:
            return param_init * 0.97
    return param_init

def linear_coef_annealing(current_param, alpha):
    return current_param * alpha

def exponential_annealing( step, param_initial, param_final, max_steps, alpha):
    return param_final + (param_initial - param_final) * alpha ** step

def episode_nums(max_learn_iters, shuffle_size, round_nums):
    total_round = max_learn_iters * shuffle_size
    episode_num = total_round // round_nums
    return episode_num

def get_log_dir(base="logs/test"):
    current_time = datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
    log_dir = os.path.join(base, current_time)
    os.makedirs(log_dir, exist_ok=True)
    return log_dir

# def _cosine_similarity(A, B):
#     similarities = np.array([cosine_similarity(A[i].reshape(1, -1), B[i].reshape(1, -1))[0, 0] for i in range(len(A))])
#     return np.mean(similarities)

def plot_cosine_similarity(simi, length):
    x = np.linspace(0, length, len(simi))
    plt.plot(x, simi, label='cos_similarity')
    plt.legend()
    plt.show()


def display_actions_prob(episodes, current_episode, display_switch):
    display_switch = False
    if episodes != []:
        if current_episode == episodes[0]:
            display_switch = True
            del episodes[0]
    return episodes, display_switch

def display_action_prob_by_learnIter(learn_iter, disp_flag, lock1 = False, lock2=True):
    display_switch = False
    if learn_iter % disp_flag == 0 and lock2:
            display_switch = True
            lock2 = False

    return display_switch, lock2


def save_training_log(train_log_dir, total_time, **params):
    """保存训练参数和时间信息到txt文件"""
    # 确保目录存在
    os.makedirs(train_log_dir, exist_ok=True)

    # 构建文件路径
    log_path = os.path.join(train_log_dir, "training_params.txt")

    # 提取参数（根据你的代码示例）
    shuffle_size = params.get('shuffle_size')
    batch_size = params.get('batch_size')
    K_epochs = params.get('K_epochs')
    max_learn_iters = params.get('max_learn_iters')
    round_nums = params.get('round_nums')
    episodes_num = params.get('episodes_num')
    advantage_coef = params.get('advantage_coef')
    critic_norm_clip = params.get('critic_norm_clip')
    entropy_coef_init = params.get('entropy_coef_init')
    entropy_coef_final = params.get('entropy_coef_final')
    entropy_coef_max_steps = params.get('entropy_coef_max_steps')
    alr_init = params.get('alr_init')
    alr_final = params.get('alr_final')
    alr_max_steps = params.get('alr_max_steps')
    clr_init = params.get('clr_init')
    clr_final = params.get('clr_final')
    clr_max_steps = params.get('clr_max_steps')
    max_score = params.get('max_score')

    # 生成日志内容
    log_content = [
        f'Total training time is {(total_time) / 60:.2f} min\n',
        f"{'Parameter Name':<20}{'Initial Value':^20}{'Final Value':^20}{'Max Steps/Epochs':>20}\n",
        '-' * 80 + '\n',
        f"{'shuffle_size':<20}{shuffle_size:^20}{'':^20}{'':>20}\n",
        f"{'batch_size':<20}{batch_size:^20}{'':^20}{'':>20}\n",
        f"{'K_epochs':<20}{K_epochs:^20}{'':^20}{'':>20}\n",
        f"{'max_learn_iters':<20}{max_learn_iters:^20}{'':^20}{'':>20}\n",
        f"{'round_nums':<20}{round_nums:^20}{'':^20}{'':>20}\n",
        f"{'episodes_num':<20}{episodes_num:^20}{'':^20}{'':>20}\n",
        f"{'advantage_coef':<20}{advantage_coef:^20}{'':^20}{'':>20}\n",
        f"{'critic_norm_clip':<20}{critic_norm_clip:^20}{'':^20}{'':>20}\n",
        f"{'entropy_coef':<20}{entropy_coef_init:^20}{entropy_coef_final:^20}{entropy_coef_max_steps:>20}\n",
        f"{'actor_lr':<20}{alr_init:^20}{alr_final:^20}{alr_max_steps:>20}\n",
        f"{'critic_lr':<20}{clr_init:^20}{clr_final:^20}{clr_max_steps:>20}\n",
        f"{'max_score':<20}{max_score:^20}{'':^20}{'':>20}\n",
        '-' * 80 + '\n',
    ]

    # 写入文件
    with open(log_path, 'w') as f:
        f.writelines(log_content)

    print(f"hyper params have been saved in: {log_path}")



