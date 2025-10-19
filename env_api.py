import numpy as np
import pandas as pd
from utils import matdata_to_np, sort_descend
import matplotlib.pyplot as plt



class EnvParam:
    def __init__(self, matdata_to_np):
        self.mtn = matdata_to_np
        self.WS = pd.DataFrame(self.mtn._import_mat_data('WS'))
        self.T = pd.DataFrame(self.mtn._import_mat_data('T'))

        self.U_W1_N = self.mtn._import_mat_data('U_W1_N').item()
        self.U_W2_N = self.mtn._import_mat_data('U_W2_N').item()
        self.U_S_N = self.mtn._import_mat_data('U_S_N').item()
        self.S_F_N = self.mtn._import_mat_data('S_F_N').item()
        self.Mis_N = self.mtn._import_mat_data('Mis_N').item()

        self.T1_N = self.mtn._import_mat_data('T1_N').item()
        self.T2_N = self.mtn._import_mat_data('T2_N').item()
        self.T3_N = self.mtn._import_mat_data('T3_N').item()

        self.lim = self.mtn._import_lim()
        self.L = pd.DataFrame(np.squeeze(self.mtn._import_mat_data('lim')))[0].values

        # Initialize platform parameters table
        self._init_platforms_params()
        # Initialize enemy parameters table
        self._init_enemy_params_table()
        # Initialize operation table
        self.build_statetables()
        # Initialize heat map
        self._init_heatmap()

        self._calculate_D_()
        self._init_Pa_and_Pd()
        # self._calculate_Pa_and_Pd()

        # Observation dimensions
        state = self.reset()
        self.n_features = self.state_dims
        self.n_actions = self.enemy_num
        self.end_step = np.sum(self.L) - 1
        self.t_step = 0

        # Objective
        self.S = 0

        # reward record
        self.distance_reward_counter = 0
        self.S_reward_counter = 0
        self.benefit_reward_counter = 0



    def _init_platforms_params(self):
        """Initialize platform parameters dataframe"""
        params = {
            'X': self.WS[0].values,
            'Y': self.WS[1].values,
            'attack_mask': self.WS[2].values,
            'detect_mask': self.WS[3].values,
            'velocity': self.WS[4].values
        }
        self.platforms_params = pd.DataFrame(params)
        self.platforms_num = self.platforms_params.shape[0]


    def _init_enemy_params_table(self):
        """Initialize enemy parameters dataframe"""
        data = {
            'X': self.T[0].values,
            'Y': self.T[1].values,
            'att_ben': self.T[2].values,
            'det_ben': self.T[3].values
        }
        self.enemy_params = pd.DataFrame(data)
        self.enemy_num = self.enemy_params.shape[0]

    def _init_operation_table(self):
        rows = self.platforms_params.shape[0]
        cols = self.enemy_params.shape[0]
        operation_table = np.zeros((rows, cols))
        self.OperationTable = pd.DataFrame(operation_table)

    def _init_action_load(self):
        self.action_load = np.ones((self.platforms_num,)) * self.enemy_num



    def _init_Pa_and_Pd(self):
        self.Pa = self.mtn._import_mat_data('Pa')
        self.Pd = self.mtn._import_mat_data('Pd')

    def build_statetables(self):
        """Initialize state tables and masks"""
        # Initialize operation table
        self._init_operation_table()
        self._init_action_load()

    def reset(self):
        """Reset environment state"""
        self.build_statetables()

        # Reward recorder
        self.score_counter = []
        self.reward_counter = []
        self.dist_recorder = []
        self.benefit_recorder = []
        self.S_counter = []

        # reset switch id
        self.LL = self.L.copy()

        # reset reward process
        self.destination = np.zeros((self.platforms_num, ), dtype=np.int32)
        self.benefit_counter = np.zeros((self.enemy_num, ),dtype=np.int32)
        self.Tmat_ = np.zeros((self.platforms_num, self.enemy_num))

        # reset action mask
        action_mask = np.array(self.mask_distribution()[0]).astype(np.int32)

        # reset state
        self.t_step = 0
        platform_parameters = self.WS.iloc[0].values
        platform_parameters = (platform_parameters - np.mean(platform_parameters)) / np.std(platform_parameters + 1e-8)
        enemy_parameters = self.T.to_numpy().flatten()
        enemy_parameters = (enemy_parameters - np.mean(enemy_parameters)) / np.std(enemy_parameters + 1e-8)
        operationtable = self.OperationTable.to_numpy().flatten() / self.enemy_num
        first_detect_u_place = np.where(self.WS[2].to_numpy() == 0)[0][0]
        state = np.hstack((self.t_step / np.sum(self.L),
                           first_detect_u_place / self.platforms_num, # platform_id
                           # action_mask,
                           platform_parameters,
                           enemy_parameters,
                           operationtable))
        self.state_dims = len(state)
        return state

    def _get_observation(self, platform_id, action_mask):
        self.t_step += 1
        self.LL[platform_id] -= 1
        platform_id = self.get_id(platform_id)
        platform_id = platform_id % self.platforms_num
        platform_parameters = self.WS.iloc[platform_id].values
        platform_parameters = (platform_parameters - np.mean(platform_parameters)) / np.std(platform_parameters + 1e-8)
        enemy_parameters = self.T.to_numpy().flatten()
        enemy_parameters = (enemy_parameters - np.mean(enemy_parameters)) / np.std(enemy_parameters + 1e-8)
        action_mask = np.array(action_mask).astype(np.int32)
        operationtable = self.OperationTable.to_numpy().flatten() / self.enemy_num
        state = np.hstack((self.t_step / np.sum(self.L),
                           platform_id / self.platforms_num,
                           # action_mask,
                           platform_parameters,
                           enemy_parameters,
                           operationtable))
        return state

    def get_id(self, id):
        if self.LL[id] == 0:
            id += 1
        return id
    '''----------------------------------------------------- Get Observation ------------------------------------------------------------------'''

    def step(self, action, platform_id, action_mask, mask_reward=0):
        """Execute one timestep"""
        if self.action_load[platform_id] != 0:
            self.OperationTable.iloc[platform_id, action] = self.action_load[platform_id]
            self.action_load[platform_id] -= 1

        # Check termination
        done = self._check_termination()

        dist_reward = self.get_distance_reward(action, platform_id)

        benefit_score = self.get_benefit_score(action)
        if self.benefit_counter[action] == 0:
            benefit_reward = benefit_score
        else:
            benefit_reward = benefit_score - self.benefit_counter[action]
        self.benefit_counter[action] = benefit_score
        self.dist_recorder.append(0.25 * dist_reward)
        self.benefit_recorder.append(0.25 * benefit_reward)

        S_score = self.get_S_reward(platform_id)
        if self.S_counter == []:
            S_reward = S_score
        else:
            S_reward = S_score - self.S_counter[-1]
        self.S_counter.append(S_score)

        # print(f'S_reward: {0.25 * S_reward:.2f}')
        # print(f'dist reward: {0.25 * dist_reward:.2f}')
        # print(f'benefit reward: {0.25 * benefit_reward:.2f}')
        # print('------------------------------------------')

        rewards = 0.25 * benefit_reward - 0.25 * dist_reward - 0.25 * S_reward
        rewards += mask_reward

        self.distance_reward_counter += 0.25 * dist_reward
        self.S_reward_counter += 0.25 * S_reward
        self.benefit_reward_counter += 0.25 * benefit_reward

        if done:
            F, S = self.objective()
            # rewards -= 0.25 * S
            # print(f'S reward: {S:.2f}')

        return self._get_observation(platform_id, action_mask), rewards, done

    def get_distance_reward(self, action, platform_id):

        num1 = self.U_W1_N + self.U_W2_N + self.U_S_N  # f3_num
        vt = self.WS.iloc[:, 4].values

        # print(f'id: {platform_id}, action: {action}')
        if platform_id < num1:
            '''无人机时间成本函数'''
            if self.OperationTable.iloc[platform_id, action] == self.enemy_num and self.LL[platform_id] != 1:
                d_f3 = self.D_[platform_id, self.platforms_num + action]
                self.Tmat_[platform_id, action] = d_f3 / vt[platform_id]
                self.destination[platform_id] = action
                # print(f'first but not last dist: {d_f3}')
            elif self.OperationTable.iloc[platform_id, action] == self.enemy_num and self.LL[platform_id] == 1:
                d_f3 = self.D_[platform_id, self.platforms_num + action]
                self.Tmat_[platform_id, action] = d_f3 / vt[platform_id]
                d_f3 += self.D_[self.platforms_num + action, platform_id]
                self.destination[platform_id] = 0
                # print(f'first and last dist: {d_f3}')
            elif self.LL[platform_id] == 1:
                d_f3 = self.D_[self.platforms_num + self.destination[platform_id], self.platforms_num + action]
                self.Tmat_[platform_id, action] = self.Tmat_[platform_id, self.destination[platform_id]] + d_f3 / vt[platform_id]
                d_f3 += self.D_[self.platforms_num + action, platform_id]
                self.destination[platform_id] = 0
                # print(f'last dist: {d_f3}')
            else:
                d_f3 = self.D_[self.platforms_num + self.destination[platform_id], self.platforms_num + action]
                self.Tmat_[platform_id, action] = self.Tmat_[platform_id, self.destination[platform_id]] + d_f3 / vt[platform_id]
                self.destination[platform_id] = action
                # print(f'inter dist: {d_f3}')
        else:
            '''雷达， 导弹时间成本函数'''
            d_f3 = self.D_[platform_id, self.platforms_num + action]
            self.Tmat_[platform_id, action] = d_f3 / vt[platform_id]
            # print(f'fast platform: {d_f3}')
        return d_f3

    def get_benefit_score(self, action):
        R = self.OperationTable.to_numpy().copy()

        A = R.copy()
        A[A != 0] = 1

        idx = A[:, action]
        pa = self.Pa[:, action]
        pw = np.prod(1 - pa * idx)
        tw = self.T.iloc[action, 2]
        f1 = tw * (1 - pw)

        pd = self.Pd[:, action]
        dw = np.prod(1 - pd * idx)
        td = self.T.iloc[action, 3]
        f2 = td * (1 - dw)
        return f1 + f2

    def get_S_reward(self, platform_id):
        num = self.platforms_num
        # 提取侦察时间
        Tmat1 = self.Tmat_[self.U_W1_N + self.U_W2_N: self.U_W1_N + self.U_W2_N + self.U_S_N + self.S_F_N, :]

        # 提取打击时间
        tm1 = self.Tmat_[:self.U_W1_N + self.U_W2_N, :]
        tm2 = self.Tmat_[num - self.Mis_N: num, :]
        Tmat2 = np.concatenate((tm1, tm2), axis=0)
        # print(pd.DataFrame(np.round(Tmat2, 1)))
        # print(pd.DataFrame(np.round(Tmat1, 1)))

        ind = (Tmat2 == 0)
        Tmat2[ind] = np.inf

        S = 0
        for k1 in range(Tmat2.shape[0]):
            for k2 in range(Tmat1.shape[0]):
                Tp = Tmat2[k1, :] - Tmat1[k2, :]
                # np.set_printoptions(precision=2, suppress=True)
                # print(f'Tp: {Tp}')
                b = (Tp < 0)
                S += sum(abs(Tp[b]))
        return S

    def objective(self):
        g1 = self.T.shape[0] # enemy_nums

        R = self.OperationTable.to_numpy().copy()
        R[R > g1] = g1
        R[R < 1] = 1

        A = self.distribute_privilege()
        B = A * R

        m1, m2 = R.shape

        num = self.U_W1_N + self.U_W2_N + self.U_S_N + self.S_F_N + self.Mis_N # platform_nums
        num1 = self.U_W1_N + self.U_W2_N + self.U_S_N # f3_num
        num2 = self.S_F_N + self.Mis_N # f4_num

        vt = self.WS.iloc[:, 4].values

        self.Tmat = np.zeros((m1, m2))

        '''无人机时间成本函数'''
        f3 = 0
        for g in range(num1):
            b = sort_descend(B[g, :])
            li = self.lim[g]
            index = b[:li]
            # print(index)

            self.Tmat[g, index[0]] = self.D_[g, m1 + index[0]] / vt[g]

            d1 = 0
            for k in range(li - 1):
                d = self.D_[m1 + index[k], m1 + index[k + 1]]
                d1 += d
                self.Tmat[g, index[k + 1]] = (d1 + self.D_[g, m1 + index[0]]) / vt[g]

            d1 = self.D_[g, m1 + index[0]] + d1 + self.D_[m1 + index[li - 1], g]
            f3 += d1

        '''雷达， 导弹时间成本函数'''
        f4 = 0
        d1 = 0
        for g in range(num1, num1 + num2):
            b = sort_descend(B[g, :])  # np.argsort(B[g, :])[::-1]
            li = self.lim[g]
            index = b[:li]

            self.Tmat[g, index] = self.D_[g, m1 + index] / vt[g]
            d = np.sum(self.D_[g, m1 + index])
            d1 += d
        f4 += d1

        '''时间冲突惩罚'''
        # 提取侦察时间
        Tmat1 = self.Tmat[self.U_W1_N + self.U_W2_N: self.U_W1_N + self.U_W2_N + self.U_S_N + self.S_F_N, :]

        # 提取打击时间
        tm1 = self.Tmat[:self.U_W1_N + self.U_W2_N, :]
        tm2 = self.Tmat[num - self.Mis_N: num, :]
        Tmat2 = np.concatenate((tm1, tm2), axis=0)
        # print(pd.DataFrame(np.round(Tmat1, 1)))
        # print(pd.DataFrame(np.round(Tmat2, 1)))

        ind = (Tmat2 == 0)
        Tmat2[ind] = np.inf

        self.S = 0
        for k1 in range(Tmat2.shape[0]):
            for k2 in range(Tmat1.shape[0]):
                Tp = Tmat2[k1, :] - Tmat1[k2, :]
                b = (Tp < 0)
                self.S += sum(abs(Tp[b]))

        '''收益函数计算'''
        f1 = 0 # 打击收益
        f2 = 0 # 侦察收益
        for g in range(m2):
            index = A[:, g]
            pw = np.prod(1 - self.Pa[:, g] * index)
            tw = self.T.iloc[g, 2]
            wv = tw * (1 - pw)
            f1 += wv

            ps = np.prod(1 - self.Pd[:, g] * index)
            ts = self.T.iloc[g, 3]
            sv = ts * (1 - ps)
            f2 += sv
            # print(f'obj benefit = { 0.25 * (wv + sv):.2f}')
        self.f3 = f3
        self.f4 = f4
        self.f1 = f1
        self.f2 = f2
        self.F = 0.25 * f3 + 0.25 * f4 - 0.25 * f1 - 0.25 * f2 + 0.25 * self.S + 0.25 * (np.sum(abs(self.L[:] - self.lim[:])) * 30)

        return -self.F, self.S

    def distribute_privilege(self):
        R = self.OperationTable.to_numpy().copy()
        [m1, m2] = R.shape
        A = np.zeros((m1, m2))

        for k in range(m1):
            k2 = sort_descend(R[k, :])  # np.argsort(R[k, :])[::-1]
            allow_target = self.lim[k]
            selected_index = k2[:allow_target]
            A[k, selected_index] = 1

        for i in range(self.U_W1_N, self.U_W1_N + self.U_W2_N): # constrain U_W2
            A[i, self.T1_N + self.T2_N : self.T1_N + self.T2_N + self.T3_N] = 0
        for i in range(self.U_W1_N + self.U_W2_N, self.U_W1_N + self.U_W2_N + self.U_S_N): # constrain U_S
            A[i, self.T1_N : self.T1_N + self.T2_N] = 0
        for i in range(self.U_W1_N + self.U_W2_N + self.U_S_N, self.U_W1_N + self.U_W2_N + self.U_S_N + self.S_F_N):
            A[i, self.T1_N: self.T1_N + self.T2_N] = 0
        for i in range(self.U_W1_N + self.U_W2_N + self.U_S_N + self.S_F_N, self.U_W1_N + self.U_W2_N + self.U_S_N + self.S_F_N + self.Mis_N):
            A[i, self.T1_N + self.T2_N: self.T1_N + self.T2_N + self.T3_N] = 0
        return A

    def mask_distribution(self):
        R = np.ones((self.platforms_num, self.enemy_num))
        [m1, m2] = R.shape
        A = np.zeros((m1, m2))

        for k in range(m1):
            k2 = sort_descend(R[k, :])
            allow_target = self.enemy_num
            selected_index = k2[:allow_target]
            A[k, selected_index] = 1

        for i in range(self.U_W1_N, self.U_W1_N + self.U_W2_N): # constrain U_W2
            A[i, self.T1_N + self.T2_N : self.T1_N + self.T2_N + self.T3_N] = 0
        for i in range(self.U_W1_N + self.U_W2_N, self.U_W1_N + self.U_W2_N +self.U_S_N): # constrain U_S
            A[i, self.T1_N : self.T1_N + self.T2_N] = 0
        for i in range(self.U_W1_N + self.U_W2_N + self.U_S_N, self.U_W1_N + self.U_W2_N + self.U_S_N + self.S_F_N):
            A[i, self.T1_N: self.T1_N + self.T2_N] = 0
        for i in range(self.U_W1_N + self.U_W2_N + self.U_S_N + self.S_F_N, self.U_W1_N + self.U_W2_N + self.U_S_N + self.S_F_N + self.Mis_N):
            A[i, self.T1_N + self.T2_N: self.T1_N + self.T2_N + self.T3_N] = 0
        return A

    def init_action_mask(self):
        rows = self.platforms_num
        cols = self.enemy_num
        mask = np.ones((rows, cols), dtype=int)
        mask = mask * self.mask_distribution()
        mask = mask.astype(np.int32)
        return mask

    def init_action_mask_forMulti(self):
        invade_action_vec = np.sum(self.mask_distribution() == 1, axis=1)
        mask = []
        for i in invade_action_vec:
            # mask.append([1] * i + [0] * (self.platforms_num - i))
            action_mask = [1] * i
            mask.append(np.array(action_mask))
        return mask


    def _calculate_D_(self):
        m1 = self.WS.shape[0]
        m2 = self.T.shape[0]
        XY = np.vstack((self.WS.iloc[:, :2], self.T.iloc[:, :2]))
        self.D_ = np.zeros((m1 + m2, m1 + m2))
        for i in range(m1 + m2):
            for j in range(m1 + m2):
                self.D_[i, j] = np.sqrt((XY[i, 0] - XY[j, 0])**2 + (XY[i, 1] - XY[j, 1])**2)
        # self.D_ = np.round(self.D_, decimals=4)

    def _calculate_Pa_and_Pd(self):
        m1 = self.WS.shape[0]
        m2 = self.T.shape[0]
        self.Pa = np.zeros((m1, m2))
        self.Pd = np.zeros((m1, m2))
        for i in range(m1):
            for j in range(m2):
                self.Pa[i, j] = self.WS.iloc[i, 2] * (0.5 + 0.5 * np.random.rand())
                self.Pd[i, j] = self.WS.iloc[i, 3] * (0.5 + 0.5 * np.random.rand())
        # self.Pa = np.round(self.Pa, decimals=4)
        # self.Pd = np.round(self.Pd, decimals=4)

    def _check_termination(self):
        """Check termination condition"""
        if self.t_step >= self.end_step:
            return True
        else:
            return False
        # if all(self.action_load == 0):
        #     return True
        # else:
        #     return False


    def _init_heatmap(self):
        x, y = self.OperationTable.shape
        self.heatmap = np.zeros((x, y))
    def get_heatmap(self):
        self.heatmap = self.heatmap + self.OperationTable.to_numpy()
    def plot_heatmap(self, num_episodes):
        plt.imshow(self.heatmap / num_episodes, cmap='hot', interpolation='nearest')
        plt.colorbar()
        plt.title('OperationTable heatmap')
        plt.show()

    '''---------------------------------------------------------------------------------------------------------------------------------------'''
    # def display_allocation_map(self):
    #     platform_x_vec = self.WS[0].to_numpy()
    #     platform_y_vec = self.WS[1].to_numpy()
    #
    #     enemy_x_vec = self.T[0].to_numpy()
    #     enemy_y_vec = self.T[1].to_numpy()
    #
    #     plt.figure()
    #     # 绘制T1类目标:黑色空心方块
    #     plt.scatter(enemy_x_vec[: self.T1_N], enemy_y_vec[: self.T1_N], 'ks', markerfacecolor='none', markersize=10)
    #
    #     # 绘制T2类目标: 红色空心圆圈
    #     plt.scatter(enemy_x_vec[self.T1_N: self.T2_N], enemy_y_vec[self.T1_N: self.T2_N],'ro', markerfacecolor='none', markersize=10)
    #
    #     # 绘制T3类目标: 蓝色叉号
    #     plt.scatter(enemy_x_vec[self.T2_N: self.T3_N], enemy_y_vec[self.T2_N: self.T3_N],'bx', markersize=10)
    #
    #     for b in range(self.U_W1_N + self.U_W2_N + self.U_S_N):

    def display_allocation(self, saved_dir):
        # 提取工作站(WS)和目标点(T)的二维坐标
        Wxy = np.array(self.WS.iloc[:, :2])  # 取工作站数据的前两列作为XY坐标
        Txy = np.array(self.T.iloc[:, :2]) # 取目标点数据的前两列作为XY坐标

        # 创建图形
        # plt.figure(figsize=(10, 8))
        fig, ax =plt.subplots(figsize=(10, 8))

        # 绘制三类目标点的空间分布
        # 第一类目标点：黑色五角星 (T1_N个)
        plt.scatter(Txy[:self.T1_N, 0], Txy[:self.T1_N, 1], marker='p', s=100, c='black', label='Class 1 Targets')

        # 第二类目标点：红色圆圈 (T2_N个)
        plt.scatter(Txy[self.T1_N:self.T1_N + self.T2_N, 0], Txy[self.T1_N:self.T1_N + self.T2_N, 1], marker='o', s=100, c='red',
                    label='Class 2 Targets')
        # 第三类目标点：蓝色叉号 (T3_N个)
        plt.scatter(Txy[self.T1_N + self.T2_N:self.T1_N + self.T2_N + self.T3_N, 0], Txy[self.T1_N + self.T2_N:self.T1_N + self.T2_N + self.T3_N, 1],
                    marker='x', s=100, c='blue', label='Class 3 Targets')

        fontsize_ = 10

        # ====================== 绘制无人机类平台路径 ======================
        total_uavs = self.U_W1_N + self.U_W2_N + self.U_S_N

        for b in range(total_uavs):
            # 获取当前平台分配的目标数量
            index = int(np.sum(self.lim[b]))

            # 获取当前label
            label = self._get_time_sequence_label(b)

            # 按优先级排序选择目标 (降序)
            sorted_indices = np.argsort(self.OperationTable.iloc[b].values)[::-1]  # 降序排列的索引

            # 提取路径坐标
            path_x = [Wxy[b, 0]] + [Txy[i, 0] for i in sorted_indices[:index]] + [Wxy[b, 0]]
            path_y = [Wxy[b, 1]] + [Txy[i, 1] for i in sorted_indices[:index]] + [Wxy[b, 1]]

            # 根据不同无人机类型设置样式
            if b < self.U_W1_N:
                # U_W1: 黑色点线+五角星
                plt.plot(path_x, path_y, 'k.-', markersize=5)
                plt.plot(Wxy[b, 0], Wxy[b, 1], 'p', markerfacecolor='k', markersize=10)
                ax.text(Wxy[b, 0], Wxy[b, 1], label, ha='left', va='bottom', fontsize=fontsize_)
            elif b < self.U_W1_N + self.U_W2_N:
                # U_W2: 红色虚线+倒三角
                plt.plot(path_x, path_y, 'r.--', markersize=5)
                plt.plot(Wxy[b, 0], Wxy[b, 1], 'v', markerfacecolor='r', markersize=10)
                ax.text(Wxy[b, 0], Wxy[b, 1], label, ha='left', va='bottom', fontsize=fontsize_)
            else:
                # U_S: 蓝色点划线+菱形
                plt.plot(path_x, path_y, 'b.-.', markersize=5)
                plt.plot(Wxy[b, 0], Wxy[b, 1], 'D', markerfacecolor='b', markersize=10)
                ax.text(Wxy[b, 0], Wxy[b, 1], label, ha='left', va='bottom', fontsize=fontsize_)

        # ====================== 绘制战斗机/导弹路径 ======================
        total_plat = total_uavs + self.S_F_N + self.Mis_N

        for k in range(total_uavs, total_plat):
            # 获取当前平台分配的目标数量
            index = int(np.sum(self.lim[k]))

            # 按优先级排序选择目标 (降序)
            sorted_indices = np.argsort(self.OperationTable.iloc[k].values)[::-1]  # 降序排列的索引

            # 获取当前label
            label = self._get_time_sequence_label(k)

            # 绘制到每个目标的直线
            for j in range(index):
                target_idx = sorted_indices[j]
                if k < total_uavs + self.S_F_N:
                    # 战斗机：蓝色虚线 + 正三角
                    plt.plot([Wxy[k, 0], Txy[target_idx, 0]],
                             [Wxy[k, 1], Txy[target_idx, 1]],
                             'b--', linewidth=1.5)
                    plt.plot(Wxy[k, 0], Wxy[k, 1], '^', markerfacecolor='b', markersize=10)
                else:
                    # 导弹：红色点划线 + 正方形
                    plt.plot([Wxy[k, 0], Txy[target_idx, 0]],
                             [Wxy[k, 1], Txy[target_idx, 1]],
                             'r-.', linewidth=1.5)
                    plt.plot(Wxy[k, 0], Wxy[k, 1], 's', markerfacecolor='r', markersize=10)

            ax.text(Wxy[k, 0], Wxy[k, 1], label, ha='left', va='bottom', fontsize=fontsize_)

        # ====================== 设置图形参数 ======================
        plt.xlim(0, 55)
        plt.ylim(0, 60)
        plt.xlabel('X Coordinate')
        plt.ylabel('Y Coordinate')
        plt.title('Platform-Target Assignment Visualization')
        plt.grid(True, linestyle='--', alpha=0.7)
        plt.legend(loc='best')
        plt.tight_layout()
        # plt.savefig(saved_dir, dpi=300, bbox_inches='tight')
        plt.savefig(saved_dir)
        plt.show()



    def display_time_sequence(self, saved_dir):
        attack_uavs = self.U_W1_N + self.U_W2_N
        detect_plat = self.U_W1_N + self.U_W2_N + self.U_S_N + self.S_F_N

        Tmatrix = pd.DataFrame(self.Tmat)
        fig, ax = plt.subplots(figsize=(12, 6))  # 调整画布大小（宽14，高10）
        x_axis_max = 0
        Missiles_counter = np.zeros((self.platforms_num, ))

        fontsize_ = 10

        for enemy in range(self.enemy_num):
            index = np.where(Tmatrix[enemy] != 0)

            for idx in index[0]:
                x = Tmatrix.iloc[idx, enemy]
                x_axis_max = x if x > x_axis_max else x_axis_max
                label = self._get_time_sequence_label(idx)

                if idx < self.U_W1_N:  # 察打无人机 （复杂任务）
                    ax.barh(enemy, width=5, left=x, color='black', height=0.6, align='center')
                    ax.text(x + 5, enemy, label, ha='left', va='center', fontsize=fontsize_)
                elif idx >= self.U_W1_N and idx < attack_uavs:  # 打击无人机
                    ax.scatter(x, enemy, marker='*', s=120, color='red', edgecolor='k')
                    ax.text(x + 1, enemy + 0.2, label, ha='left', va='bottom', fontsize=fontsize_)
                elif idx >= attack_uavs and idx < detect_plat:  # 侦察无人机 和 雷达
                    ax.barh(enemy, width=5, left=x, color='blue', height=0.6, align='center')
                    ax.text(x + 5, enemy, label, ha='left', va='center', fontsize=fontsize_)
                else:  # 武器发射平台
                    x = Missiles_counter[idx] + x if Missiles_counter[idx] == 0 else Missiles_counter[idx] + x + 3
                    ax.scatter(x, enemy, marker='*', s=120, color='red', edgecolor='k')
                    ax.text(x + 1, enemy + 0.2, label, ha='left', va='bottom', fontsize=fontsize_)
                    Missiles_counter[idx] = x

        ax.set_xlabel('Time(s)', fontsize=10)
        ax.set_xticks(range(0, int(x_axis_max) + 20, 10))
        ax.grid(axis='x', linestyle='--', alpha=0.7)

        ax.set_ylabel('Target', fontsize=10)
        ax.set_yticks(list(range(self.enemy_num)))
        ax.grid(axis='y', linestyle='--', alpha=0.7)


        plt.title('Platform-Target Time Sequence')
        plt.tight_layout()
        # plt.savefig(saved_dir, dpi=300, bbox_inches='tight')
        plt.savefig(saved_dir)
        plt.show()  # 显示图形

    def _get_time_sequence_label(self, idx):
        if idx < self.U_W1_N:
            return f'ADU_{idx}'
        elif idx >= self.U_W1_N and idx < self.U_W1_N + self.U_W2_N:
            return f'AttU_{idx - self.U_W1_N}'
        elif idx >= self.U_W1_N + self.U_W2_N and idx < self.U_W1_N + self.U_W2_N + self.U_S_N:
            return f'DetU_{idx - self.U_W1_N + self.U_W2_N}'
        elif idx >= self.U_W1_N + self.U_W2_N + self.U_S_N and idx < self.U_W1_N + self.U_W2_N + self.U_S_N + self.S_F_N:
            return f'Radar_{idx - self.U_W1_N + self.U_W2_N + self.U_S_N}'
        else:
            return f'Mis_{idx - self.U_W1_N + self.U_W2_N + self.U_S_N + self.S_F_N}'


if __name__ == "__main__":
    # file_path = r"D:\pycharm_projects\RF_learning\MEGA\MEGA\MEHA\MEHA\m1.mat"
    # file_path = r"MEGA_mat.mat"
    # file_path = r"D:\pycharm_projects\RF_learning\MEGA\MEGA\MEHA\MEHA\choose\1\1e.mat"
    file_path = r"D:\pycharm_projects\RF_learning\MEGA\MEGA\MEHA\MEHA\算法对比\t1-1.mat"
    mtn = matdata_to_np(file_path)
    env = EnvParam(mtn)
    state = env.reset()

    print(env.OperationTable)
    print(env.mask_distribution())
    print(env.L)
    # print(env.lim)
    # print(env.init_action_mask_forMulti())

    # print(env.WS[2].to_numpy())
    # print(np.where(env.WS[2].to_numpy() == 0))
    # print(np.where(env.WS[2].to_numpy() == 0)[0])
    # print(np.where(env.WS[2].to_numpy() == 0)[0][0])

    # env.OperationTable = pd.DataFrame(mtn._import_mat_data('RR')[:, :, 3])
    # F, _ = env.objective()
    # print(F)

    # print(env.D_)
    # obs = env.reset()
    # a = np.ones(env.OperationTable.shape)
    # env.OperationTable = pd.DataFrame(a)
    # for _ in range(10):
    #     env.get_heatmap()
    # env.plot_heatmap()



    # print(' ---- OperationTable ---- ')
    # print(env.OperationTable)
    # print(' ---- State ---- ')
    # print(env.platforms_params)
    # print(env.enemy_params)






