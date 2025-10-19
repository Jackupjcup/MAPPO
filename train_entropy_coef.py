import torch
import numpy as np
import random
from multi_PPO import PPOAgent
from env_api import EnvParam
from utils import (
    matdata_to_np, episode_nums, get_log_dir, display_actions_prob, linear_annealing,
    display_action_prob_by_learnIter, save_training_log
    )
from torch.utils.tensorboard import SummaryWriter
import time
import os
import datetime
import warnings
# warnings.filterwarnings('error', category=RuntimeWarning)

"""
cd multi_ppo_torch
tensorboard --logdir=logs/MEHA/m1 --port=6006

conda activate py311_with_torch
python D:\pycharm_projects\torch_projects\multi_ppo_torch\main.py
"""

np.set_printoptions(precision=2, suppress=True)

if __name__ == "__main__":
    print(os.getcwd())
    # Set random seed
    seed = 1
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    # Load environment and mat2numpy module
    file_path = r"D:\pycharm_projects\RF_learning\MEGA\MEGA\MEHA\MEHA\m2.mat"
    mtn = matdata_to_np(file_path)
    env = EnvParam(mtn)

    # Hyperparameters
    shuffle_size = 26 * 20
    batch_size = 64
    K_epochs = 4
    max_learn_iters = 500
    round_nums = env.end_step + 1
    auto_start_step = shuffle_size // round_nums + 1
    episodes_num = episode_nums(max_learn_iters, shuffle_size, round_nums)
    annealing_max_steps = episodes_num

    advantage_coef = 1
    critic_norm_clip = 0.5#1e9

    # init entropy  coef list
    # entropy_coef_init_list = [0.11, 0.12, 0.13, 0.14, 0.15, 0.16, 0.17, 0.18]
    entropy_coef_init_list = [0.15, 0.18]
    entropy_coef_max_steps = annealing_max_steps

    alr_init = 2e-4
    alr_final = 2e-4
    alr_max_steps = annealing_max_steps

    clr_init = 9e-5
    clr_final = 9e-5
    clr_max_steps = annealing_max_steps

    max_score_list = []
    disp_switch = False

    total_start_time = time.time()

    current_time = datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
    whole_log_dir_init = 'train_entropy_logs/' + current_time
    log_dir_init = os.path.join(whole_log_dir_init, 'tensorboard_logs')
    plot_dir_init = os.path.join(whole_log_dir_init, 'plots')

    # saved models
    save_dir = 'saved_models/' + file_path[-6: -4]

    for entropy_coef in entropy_coef_init_list:
        log_dir = os.path.join(log_dir_init, file_path[-6:-4], str(entropy_coef))
        summary_writer = SummaryWriter(log_dir)

        hparams = {
            'shuffle_size': shuffle_size,
            'batch_size': batch_size,
            'K_epochs': K_epochs,
            'max_learn_iters': max_learn_iters,
            'episodes_num': episodes_num,
            'advantage_coef': advantage_coef,
            'critic_norm_clip': critic_norm_clip,
            'entropy_coef_init': entropy_coef,
            'entropy_coef_final': entropy_coef,
            'entropy_coef_max_steps': entropy_coef_max_steps,
            'alr_init': alr_init,
            'alr_final': alr_final,
            'alr_max_steps': alr_max_steps,
            'clr_init': clr_init,
            'clr_final': clr_final,
            'clr_max_steps': clr_max_steps,
        }

        plot_log_dir = os.path.join(plot_dir_init, file_path[-6:-4], str(entropy_coef))

        for name, value in hparams.items():
            summary_writer.add_text(f"Hyperparam/{name}", str(value), global_step=0)

        agent = PPOAgent(
            env=env, actor_alpha=alr_init, critic_alpha=clr_init,
            batch_size=batch_size, shuffle_size=shuffle_size, K_epochs=K_epochs,
            gamma=0.99, lambda_=0.95, clip=0.2, entropy_coef=entropy_coef,
            num_episodes=episodes_num, AdvCoef=advantage_coef,
            norm_clip=critic_norm_clip, log_writer=summary_writer,
            k_threshold=3
        )

        learn_iters = 0
        cst = 0
        score_hist = []
        cos_similar = 0

        start_time = time.time()

        for episode in range(episodes_num):
            state = env.reset()
            done = False
            score = 0
            t = 0
            mask = env.init_action_mask_forMulti()

            agent.actor_alpha = linear_annealing(episode, alr_init, alr_final, alr_max_steps)
            agent.critic_alpha = linear_annealing(episode, clr_init, clr_final, clr_max_steps)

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

            summary_writer.add_scalar("Score", score, global_step=episode)

            avg_score = np.mean(score_hist[-100:])
            score_hist.append(score)

            print(' ---- episode', episode, 'Score %.1f' % score, 'Avg score %.1f' % avg_score, 'Max score %.1f' % max(score_hist),
                  'learning_steps', learn_iters, 'objective %.2f' % -env.F, 'entropy coef %.3f' % agent.entropy_coef)

            if len(score_hist) > 10 and score >= max(score_hist) and score_hist.count(max(score_hist)) == 1:
                print(f'new max score\n{env.OperationTable}')

        end_time = time.time()

        max_score_list.append(max(score_hist))

        if cst > 0 * env.end_step + 1:
            if plot_log_dir is None:
                print(f'Total training time is {(end_time - start_time) / 60:.2f} min\n')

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
                print(f"{'entropy_coef':<20}{entropy_coef:^20}{entropy_coef:^20}{entropy_coef_max_steps:>20}")
                print(f"{'actor_lr':<20}{alr_init:^20}{alr_final:^20}{alr_max_steps:>20}")
                print(f"{'critic_lr':<20}{clr_init:^20}{clr_final:^20}{clr_max_steps:>20}")
                print(f"{'max_score':<20}{max(score_hist):^20}{'':^20}{'':>20}\n")
                print('-' * 80)
            else:
                save_training_log(plot_log_dir,
                                  (end_time - total_start_time),
                                  shuffle_size=shuffle_size,
                                  batch_size=batch_size,
                                  K_epochs=K_epochs,
                                  max_learn_iters=max_learn_iters,
                                  round_nums=round_nums,
                                  episodes_num=episodes_num,
                                  advantage_coef=advantage_coef,
                                  critic_norm_clip=critic_norm_clip,
                                  entropy_coef_init=entropy_coef,
                                  entropy_coef_final=entropy_coef,
                                  entropy_coef_max_steps=entropy_coef_max_steps,
                                  alr_init=alr_init,
                                  alr_final=alr_final,
                                  alr_max_steps=alr_max_steps,
                                  clr_init=clr_init,
                                  clr_final=clr_final,
                                  clr_max_steps=clr_max_steps,
                                  max_score=max(score_hist)
                                  )

            if max_score_list == [] or max(score_hist) >= max(max_score_list):
                agent.save_models(save_dir=save_dir)

            # Plot learning curve
            x = np.linspace(1, len(score_hist), len(score_hist))
            agent.plot_learning_curve(x, score_hist, plot_log_dir)

            # Plot loss curve
            agent.plot_loss_curve(length=len(score_hist), saved_dir=plot_log_dir)

    total_end_time = time.time()
    print(f'total training time is {(total_end_time - total_start_time) / 60:.2f} min')






