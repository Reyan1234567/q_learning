from agent import GridAgent
from env import GridWorld, actions
from random_agent import RandomAgent
from train import train
from visualize import visualize

def evaluate(world:GridWorld, agent:GridAgent|RandomAgent):
    world.reset()
    total_reward, steps, successful_steps, hazard_hit = 0, 0, 0, 0
    for _ in range(world.max_steps):
        steps+=1
        action=agent.choose_action(world.agent_pos, False)
        _, reward, reached_goal, done, info=world.step(action)
        total_reward += reward
        hazard_hit+=info.get('hit_hazard', 0)
        if done:
            if reached_goal: 
                successful_steps+=steps
                # print("GOAL ATTAINED")
                # world.render()
                world.reset()
                break
            # print("GOAL NOT ATTAINED")
            # world.render()
            world.reset()
    return {
        "return":total_reward,
        "successful_steps":successful_steps,
        "goal_reached":reached_goal,
        "hazard_hit":hazard_hit
    }

# if __name__=="__main__":
#     world=GridWorld(
#         max_length=(20, 20),
#         start_cell=(3, 0),
#         goal_cell=(3, 11),
#         wall_cells=set(),
#         hazard_cells={(2, 3), (2, 6), (1, 8)},
#         max_steps=200,
#         goal_reward=-1.0,
#     )
#     agent=GridAgent(
#         actions=list(actions),
#         epsilon=1,
#         epsilon_decay=0.995,
#         min_epsilon=0.05,
#         seed=42
#     )
#     successful_steps=0
#     returns=0
#     goal_reached=0
#     hazard_hit=0

#     for i in range(1000):
#         train(world, agent, True)
#     print(f"{'='*25}")
#     for i in range(50):
#         res=evaluate(world, agent)
#         successful_steps+=res['successful_steps']
#         returns+=res['return']
#         goal_reached+=res['goal_reached']
#         hazard_hit+=res['hazard_hit']

#     print(f"""
#         number_of_goal_reached:{goal_reached}
#         average_hazard_hit:{hazard_hit/50}
#         success_rate:{(goal_reached/50)*100}%
#         average_return:{returns/50}
#         average_steps_to_goal:{successful_steps/goal_reached if goal_reached else 0}
#     """)

#     print(f"{'='*20}")
#     print(f"{'='*20}")

#     successful_steps=0
#     returns=0
#     goal_reached=0
#     hazard_hit=0

#     random_agent=RandomAgent(actions=list(actions), seed=43)
#     for i in range(50):
#         res=evaluate(world, random_agent)
#         successful_steps+=res['successful_steps']
#         returns+=res['return']
#         goal_reached+=res['goal_reached']
#         hazard_hit+=res['hazard_hit']

#     print(f"""
#         number_of_goal_reached:{goal_reached}
#         average_hazard_hit:{hazard_hit/50}
#         success_rate:{(goal_reached/50)*100}%
#         average_return:{returns/50}
#         average_steps_to_goal:{successful_steps/goal_reached if goal_reached else 0}
#     """)
