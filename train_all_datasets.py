import torch
import numpy as np
import random
from multi_PPO import PPOAgent
from env_api import EnvParam
from utils import (
    matdata_to_np, episode_nums, get_log_dir, display_actions_prob, linear_annealing,
    display_action_prob_by_learnIter, save_training_log, linear_annealing_after_exploration
    )
from torch.utils.tensorboard import SummaryWriter
import time
import datetime
import os
import warnings
# warnings.filterwarnings('error', category=RuntimeWarning)

"""
cd multi_ppo_torch
tensorboard --logdir=logs/MEHA/m5 --port=6006
"""

np.set_printoptions(precision=2, suppress=True)

if __name__ == "__main__":
    # Set random seed
    seed = 1
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    # Load environment and mat2numpy module
    file_path_vec = reversed([1, 2, 3, 4, 5])
    current_time = datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
    train_saved_dir = os.path.join('loop_plots', current_time)
    os.makedirs(train_saved_dir, exist_ok=True)
    total_start_time = time.time()

    for i in file_path_vec:
        file_path = f"D:\pycharm_projects\RF_learning\MEGA\MEGA\MEHA\MEHA\m{i}.mat"
        # file_path = f"D:\\pycharm_projects\\RF_learning\\MEGA\MEGA\\MEHA\\MEHA\\算法对比\\t2-{i}.mat"
        # file_path = f"D:\pycharm_projects\\RF_learning\\MEGA\\MEGA\\MEHA\\MEHA\\choose\\{i}\\0.mat"
        print(f'file_path: {file_path}')

        mtn = matdata_to_np(file_path)
        env = EnvParam(mtn)

        # log_dir = get_log_dir('loop_logs/' + file_path[-12:-4])
        log_dir = os.path.join('loop_logs/all_in_all/', current_time, file_path[-6: -4])
        summary_writer = SummaryWriter(log_dir)

        # saved models
        save_dir = 'saved_models/' + file_path[-6: -4]

        plot_saved_dir = os.path.join(train_saved_dir, file_path[-6: -4])
        os.makedirs(plot_saved_dir, exist_ok=True)

        # Hyperparameters
        shuffle_size = 26 * 20
        batch_size = 64
        K_epochs = 4
        max_learn_iters = 800
        round_nums = env.end_step + 1
        auto_start_step = shuffle_size // round_nums + 1
        episodes_num = episode_nums(max_learn_iters, shuffle_size, round_nums)
        annealing_max_steps = episodes_num

        advantage_coef = 1
        critic_norm_clip = 0.5#1e9

        entropy_coef_init = 0.18
        entropy_cef_adp_start = 0.15
        entropy_coef_final = 0.08
        entropy_coef_max_steps = annealing_max_steps
        annealing_start_iter = max_learn_iters * 0.4

        alr_init = 5e-4
        alr_final = 5e-4
        alr_max_steps = annealing_max_steps

        clr_init = 3e-4
        clr_final = 3e-4
        clr_max_steps = annealing_max_steps

        learn_iters = 0
        cst = 0
        score_hist = []
        cos_similar = 0

        disp_switch = False
        disp_episodes = list(np.linspace(0, episodes_num, 100).astype(np.int32))
        print(f'episode displaying action probs：\n{disp_episodes}')

        hparams = {
            'shuffle_size': shuffle_size,
            'batch_size': batch_size,
            'K_epochs': K_epochs,
            'max_learn_iters': max_learn_iters,
            'episodes_num': episodes_num,
            'advantage_coef': advantage_coef,
            'critic_norm_clip': critic_norm_clip,
            'entropy_coef_init': entropy_coef_init,
            'entropy_coef_final': entropy_coef_final,
            'entropy_coef_max_steps': entropy_coef_max_steps,
            'alr_init': alr_init,
            'alr_final': alr_final,
            'alr_max_steps': alr_max_steps,
            'clr_init': clr_init,
            'clr_final': clr_final,
            'clr_max_steps': clr_max_steps,
        }

        for name, value in hparams.items():
            summary_writer.add_text(f"Hyperparam/{name}", str(value), global_step=0)

        agent = PPOAgent(
            env=env, actor_alpha=alr_init, critic_alpha=clr_init,
            batch_size=batch_size, shuffle_size=shuffle_size, K_epochs=K_epochs,
            gamma=0.99, lambda_=0.95, clip=0.2, entropy_coef=entropy_coef_init,
            num_episodes=episodes_num, AdvCoef=advantage_coef,
            norm_clip=critic_norm_clip, log_writer=summary_writer,
            k_threshold=3
        )

        start_time = time.time()

        for episode in range(episodes_num):
            state = env.reset()
            done = False
            score = 0
            t = 0
            mask = env.init_action_mask_forMulti()

            if learn_iters >= annealing_start_iter:
                agent.entropy_coef = linear_annealing_after_exploration(start_iter=annealing_start_iter,
                                                                        end_iter=max_learn_iters,
                                                                        param_init=entropy_cef_adp_start,
                                                                        param_final=entropy_coef_final,
                                                                        current_iter=learn_iters)
            agent.actor_alpha = linear_annealing(episode, alr_init, alr_final, alr_max_steps)
            agent.critic_alpha = linear_annealing(episode, clr_init, clr_final, clr_max_steps)


            disp_episodes, disp_switch = display_actions_prob(disp_episodes, episode, disp_switch)

            while not done:
                platform_id = int(state[1] * env.platforms_num)
                action_mask = np.array(mask[platform_id])

                action, log_prob, value, action_mask_, probs = agent.multi_get_action(state, action_mask, platform_id)

                next_state, reward, done = env.step(
                    agent.id_action_judge(action, platform_id).item(),
                    platform_id,
                    action_mask_.numpy()
                )
                score += reward

                if disp_switch:
                    print(f'platform id: {platform_id}, prob: {np.array(probs)}, action: {agent.id_action_judge(action, platform_id)}, reward: {reward:.2f}')

                agent.transition(state, platform_id, next_state, action, action_mask, log_prob, value, reward, done)

                state = next_state
                mask[platform_id] = np.array(action_mask_)
                t += 1
                cst += 1

                if cst % shuffle_size == 0:
                    agent.learn()
                    learn_iters += 1
                    agent.K_epochs = K_epochs

            summary_writer.add_scalar("Score", score, global_step=episode)

            avg_score = np.mean(score_hist[-100:])
            score_hist.append(score)

            print(' ---- episode', episode, 'Score %.1f' % score, 'Avg score %.1f' % avg_score, 'Max score %.1f' % max(score_hist),
                  'learning_steps', learn_iters, 'objective %.2f' % -env.F, 'entropy coef %.3f' % agent.entropy_coef)

            if len(score_hist) > 10 and score >= max(score_hist):
                print(f'new max score\n{env.OperationTable}')
                agent.K_epochs = K_epochs #+ 2

        end_time = time.time()
        single_training_time = end_time - start_time

        if cst > 100 * env.end_step + 1:
            if plot_saved_dir is None:
                print(f'Total training time is {- (total_start_time - end_time) / 60:.2f} min\n')

                print(f"{'Parameter Name':<20}{'Initial Value':^20}{'Final Value':^20}{'Max Steps/Epochs':>20}")
                print('-' * 80)
                print(f"{'shuffle_size':<20}{shuffle_size:^20}{'':^20}{'':>20}")
                print(f"{'batch_size':<20}{batch_size:^20}{'':^20}{'':>20}")
                print(f"{'K_epochs':<20}{K_epochs:^20}{'':^20}{'':>20}")
                print(f"{'max_learn_iters':<20}{max_learn_iters:^20}{'':^20}{'':>20}")
                print(f"{'round_nums':<20}{round_nums:^20}{'':^20}{'':>20}")
                print(f"{'episodes_num':<20}{episodes_num:^20}{'':^20}{'':>20}")
                print(f"{'advantage_coef':<20}{advantage_coef:^20}{'':^20}{'':>20}")
                print(f"{'critic_norm_clip':<20}{critic_norm_clip:^20}{'':^20}{'':>20}")
                print(f"{'entropy_coef':<20}{entropy_coef_init:^20}{entropy_coef_final:^20}{entropy_coef_max_steps:>20}")
                print(f"{'actor_lr':<20}{alr_init:^20}{alr_final:^20}{alr_max_steps:>20}")
                print(f"{'critic_lr':<20}{clr_init:^20}{clr_final:^20}{clr_max_steps:>20}")
                print(f"{'max_score':<20}{max(score_hist):^20}{'':^20}{'':>20}\n")
                print('-' * 80)
            else:
                save_training_log(plot_saved_dir,
                                  (total_start_time - end_time),
                                  shuffle_size=shuffle_size,
                                  batch_size=batch_size,
                                  K_epochs=K_epochs,
                                  max_learn_iters=max_learn_iters,
                                  round_nums=round_nums,
                                  episodes_num=episodes_num,
                                  advantage_coef=advantage_coef,
                                  critic_norm_clip=critic_norm_clip,
                                  entropy_coef_init=entropy_coef_init,
                                  entropy_coef_final=entropy_coef_final,
                                  entropy_coef_max_steps=entropy_coef_max_steps,
                                  alr_init=alr_init,
                                  alr_final=alr_final,
                                  alr_max_steps=alr_max_steps,
                                  clr_init=clr_init,
                                  clr_final=clr_final,
                                  clr_max_steps=clr_max_steps,
                                  max_score=max(score_hist)
                                  )

            agent.save_models(save_dir=save_dir)

            # Plot learning curve
            x = np.linspace(1, len(score_hist), len(score_hist))
            agent.plot_learning_curve(x, score_hist, saved_dir=plot_saved_dir)

            # Plot loss curve
            agent.plot_loss_curve(length=len(score_hist), saved_dir=plot_saved_dir)

            # Plot mean ratios
            # agent.plot_mean_ratios(length=len(score_hist))

            # # Plot mean advantages
            # agent.plot_advantages_curve(length=len(score_hist))

            # Plot heat map
            # env.plot_heatmap(num_episodes=episodes_num)

            # Plot z_score
            # agent.plot_z_score_curve(length=len(score_hist))

            # Plot cosine similarity
            # plot_cosine_similarity(simi=cos_similarity_hist, length=len(score_hist))


    total_end_time = time.time()
    total_time = total_end_time - total_start_time
    print(' *** ALL TRAININGS HAVE BEEN DONE *** ')
    print(f' *** Total time is {total_time / 60:.2f} min *** ')




