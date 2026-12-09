from agent import GridAgent, SarsaAgent
from env import GridWorld, actions

def train(world:GridWorld, agent:GridAgent, explore:bool):
    world.reset()
    hazards_hit, goal_reached, total_rewards, steps=0,0,0,0
    for _ in range(world.max_steps):
        steps+=1
        current_state=world.agent_pos
        action=agent.choose_action(world.agent_pos, explore)
        agent_pos,reward, reached_goal, done, info=world.step(action)
        agent.update(current_state, action, reward, agent_pos, reached_goal)
        hazards_hit+=info.get('hit_hazard', 0)
        goal_reached+=reached_goal
        total_rewards+=info.get("reward", 0)
        if done: 
            world.reset()
            if reached_goal:
                break
    agent.decay_epsilon()
    return {"total_rewards":total_rewards, "total_steps":steps}
    # print(f"Hazards hit: {hazards_hit}, Goal Reached: {goal_reached}, Steps taken: {info.get('steps', 0)}, Total Rewards: {total_rewards}")

def train_sarsa(world:GridWorld, agent:SarsaAgent, explore:bool):
    state=world.reset()
    action = agent.choose_action(state, explore)
    hazards_hit, goal_reached, total_rewards, steps=0,0,0,0
    for _ in range(world.max_steps):
        steps+=1
        new_state,reward, reached_goal, done, info=world.step(action)
        next_action = None if reached_goal else agent.choose_action(new_state, explore)
        agent.update(state, action, reward, new_state, next_action, reached_goal)
        hazards_hit+=info.get('hit_hazard', 0)
        goal_reached+=reached_goal
        total_rewards+=info.get("reward", 0)
        if done: 
            world.reset()
            if reached_goal:
                break
        action=next_action
        state=new_state
    agent.decay_epsilon()
    return {"total_rewards":total_rewards, "total_steps":steps}