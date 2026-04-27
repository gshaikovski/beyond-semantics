import os
import sys
import json
import argparse
from rich import print
from copy import deepcopy
from tqdm import tqdm
import matplotlib.pyplot as plt

DEBUG = False

def parse_response_maze(response, DEBUG = False):
    """
    Parse the response from the model
    """


    # Get each action from the response till "eos"
    operations = []
    plan = []
    string_response = []
    i = 0
    operation_syntax_error = False
    plan_syntax_error = False
    while i < len(response):
        # print(f"[*] Parsing action: {response[i]}")
        if response[i] == "bos":
            i += 1
            continue
        if response[i] == "eos":
            break
        if response[i] == "plan":
            action = ' '.join(response[i:i+3])
            if "create" in action or "close" in action or "eos" in action:
                extra_action = [j for j in response[i:i+3] if "create" in j or "close" in j or "eos" in j][0]
                if DEBUG:
                    print(f"[-] Syntax error: {action}")
                plan_syntax_error = True
                i=i+action.split(" ").index(extra_action)
            else:
                string_response.append(action)
                i += 3
        elif response[i] == "create":
            action = ' '.join(response[i:i+5])
            if  "close" in action or "eos" in action or "plan" in action:
                extra_action = [j for j in response[i:i+5] if "close" in j or "eos" in j or "plan" in j][0]
                if DEBUG:
                    print(f"[-] Syntax error: {action}")
                operation_syntax_error = True
                i=i+action.split(" ").index(extra_action)
            else:
                string_response.append(action)
                try:
                    action = {
                        'action': 'create',
                        'coordinates': (int(response[i+1]), int(response[i+2])),
                        'cost': int(response[i+3][1:]),
                        'heuristic': int(response[i+4][1:])
                    }
                    operations.append(action)
                except Exception as e:
                    operation_syntax_error = True

                i += 5
        elif response[i] == "close":
            action = ' '.join(response[i:i+5])
            if "create" in action or "eos" in action or "plan" in action:
                extra_action = [j for j in response[i:i+5] if "create" in j or "eos" in j or "plan" in j][0]
                if DEBUG:
                    print(f"[-] Syntax error: {action}")
                operation_syntax_error = True
                i=i+action.split(" ").index(extra_action)
            else:
                string_response.append(action)
                try:
                    action = {
                        'action': 'close',
                        'coordinates': (int(response[i+1]), int(response[i+2])),
                        'cost': int(response[i+3][1:]),
                        'heuristic': int(response[i+4][1:])
                    }
                    operations.append(action)
                except Exception as e:
                    operation_syntax_error = True
                i += 5
        else:
            if DEBUG:
                print(f"Unknown action: {response[:i]} {response[i:]}")
            operation_syntax_error = True
            i += 1
    if not plan_syntax_error:
        while len(string_response) > 0 and "plan" in string_response[-1]:
            list_action = string_response[-1].split(' ')
            try:
                action = {
                    'action': list_action[0],
                    'coordinates': (int(list_action[1]), int(list_action[2])),
                }
                plan.append(action)
            except Exception as e:
                plan_syntax_error = True
                break
            string_response.pop()
    plan.reverse()
    if len(plan) == 0:
        plan_syntax_error = True
    return operations, plan, string_response, operation_syntax_error, plan_syntax_error

def parse_prompt_maze(prompt, DEBUG = False, maze_size = (10, 10)):
    """
    Parse the prompt from the prompt. Get the start and goal coordinates. and the walls of the maze.
    """
    walls = []
    for i in range(len(prompt)):
        if prompt[i] == "start":
            start = (int(prompt[i+1]), int(prompt[i+2]))
        elif prompt[i] == "goal":
            goal = (int(prompt[i+1]), int(prompt[i+2]))
        elif prompt[i] == "wall":
            walls.append((int(prompt[i+1]), int(prompt[i+2])))

    # Create maze matrix with walls as 1 and empty spaces as 0
    maze = [[0 for _ in range(maze_size[0])] for _ in range(maze_size[1])]
    for wall in walls:
        maze[wall[0]][wall[1]] = 1
    maze[start[0]][start[1]] = 2
    maze[goal[0]][goal[1]] = 3
    if DEBUG:
        print(maze)
    return start, goal, walls, maze

def get_neighbors(coordinates, walls):
    """
    Get the neighbors of a node
    """
    neighbors = []
    for dx, dy in [(1, 0), (-1, 0), (0, 1), (0, -1)]:
        neighbor = (coordinates[0] + dx, coordinates[1] + dy)
        if neighbor not in walls:
            neighbors.append(neighbor)
    return neighbors

def get_manhattan_distance(coordinates1, coordinates2):
    """
    Get the manhattan distance between two coordinates
    """
    return abs(coordinates1[0] - coordinates2[0]) + abs(coordinates1[1] - coordinates2[1])

def evaluate_trace_response(response, prompt, maze_size=(10, 10)):
    """
    Evaluate the trace response by simulating A* search.
    Returns (is_valid, list_of_errors)
    """
    # print(f"Evaluating trace response...{len(prompt)}, {len(response)}")
    response = [x for x in response if x != "solution" and x != "end"]
    start, goal, walls, _ = parse_prompt_maze(prompt, DEBUG, maze_size)
    operations, llm_plan, string_response, operation_syntax_error, plan_syntax_error = parse_response_maze(response, DEBUG)
    # if len(llm_plan) == 0:
    #     print(f"Empty plan: {response}")
    trace_is_valid = False
    llm_plan_is_valid = False
    if DEBUG:
        print(operations)
    errors = []
    llm_plan_errors = []
    if DEBUG:
        if plan_syntax_error and not operation_syntax_error:
            print(f"==========================Plan syntax error but not operation syntax error")
    if operation_syntax_error:
        errors.append("[TRACE ERROR: operation_syntax_error] Syntax error in operation format")
        trace_is_valid = False
    if plan_syntax_error:
        llm_plan_errors.append("[PLAN ERROR: plan_syntax_error] Syntax error in plan format")
        llm_plan_is_valid = False
    # Initialize A* data structures
    initial_heuristic = get_manhattan_distance(start, goal)
    open_list = [(start[0], start[1], 0, initial_heuristic)]  # list of (x,y,cost,heuristic)
    closed_list = []
    parent_dict_for_plan = {}
    last_closed = None
    g_score = {}
    # Simulate A* operations
    for op in operations:
        coords = op['coordinates']
        x, y = coords
        if DEBUG:
            print(f"Processing operation: {op}")
            print(f"Open list: {open_list}")
        # Check if coordinates are valid (within 0-9 bounds)
        if not (0 <= x <= maze_size[0] - 1 and 0 <= y <= maze_size[1] - 1):
            errors.append(f"[TRACE ERROR: invalid_coordinates] Invalid coordinates: ({x}, {y})")
            continue

        # Check if coordinates are walls
        if coords in walls:
            errors.append(f"[TRACE ERROR: create_close_wall] Attempted to create/close wall at ({x}, {y})")
            continue

        if op['action'] == 'create':
            if last_closed is None:
                errors.append(f"[TRACE ERROR: first_create_not_last_closed] Attempted to create node ({x}, {y}) without closing anything first.")
                continue
            else:
                # Get neighbors of last closed node
                neighbors = get_neighbors(last_closed['coordinates'], walls)
                if coords not in neighbors:
                    errors.append(f"[TRACE ERROR: create_non_neighbor] Attempted to create node ({x}, {y}) that is not a neighbor of the last closed node ({last_closed['coordinates'][0]}, {last_closed['coordinates'][1]})")
                    continue
            # Check if node is already in closed list
            if coords in closed_list:
                errors.append(f"[TRACE ERROR: create_already_closed] Attempted to create node ({x}, {y}) that is already closed")
                continue

            # Check if node already exists in open list with any cost/heuristic
            existing_entries = [(i, entry) for i, entry in enumerate(open_list) if entry[0] == x and entry[1] == y]
            if existing_entries:
                # If exists, update cost/heuristic if new values are lower
                idx, entry = existing_entries[0]
                if op['cost'] < entry[2]:
                    open_list[idx] = (x, y, op['cost'], op['heuristic'])
                    # print(f"Updated open list entry: {open_list[idx]} which was originally {entry}")
                    # # print the open list
                    # print(f"Open list: {open_list}")
            else:
                # Add new entry if not found
                open_list.append((x, y, op['cost'], op['heuristic']))
            if last_closed is not None:
                # If this is a new node or we found a better path
                if coords not in g_score or op['cost'] < g_score[coords]:
                    g_score[coords] = op['cost']
                    parent_dict_for_plan[coords] = last_closed['coordinates']
            else:
                # For the initial node (no parent)
                g_score[coords] = op['cost']


        elif op['action'] == 'close':
            # Check if node is in open list
            if not any((coords[0], coords[1], op['cost'], op['heuristic']) == (x,y,c,h) for x,y,c,h in open_list):
                errors.append(f"[TRACE ERROR: close_not_in_open_list] Attempted to close node ({x}, {y}) that is not in open list")
                continue
            # Check if node is the lowest f value in open list
            # lowest_f_value = min([(c+h, (x,y,c,h)) for x,y,c,h in open_list], key=lambda x: x[0])
            # node_f_value = op['cost'] + op['heuristic']
            # if node_f_value != lowest_f_value[0]:
            #     errors.append(f"[TRACE ERROR: close_not_lowest_f_value] Attempted to close node ({x}, {y}) that is not the lowest f value in open list, f value is {node_f_value} and lowest f value is {lowest_f_value[0]} for node {lowest_f_value[1]}")
            #     continue

            # Move from open to closed list
            # remove the first occurence of the op x,y,c,h from open list
            index_to_remove = open_list.index((coords[0], coords[1], op['cost'], op['heuristic']))
            open_list.pop(index_to_remove)
            closed_list.append(coords)
            last_closed = deepcopy(op)
            # Get successors of the node
    extracted_plan = []
    # Check if goal was reached
    if goal not in closed_list:
        errors.append("[TRACE ERROR: goal_not_reached] Goal was not reached")
    else:
        # Extract plan

        current_node = goal
        if DEBUG:
            print(parent_dict_for_plan, closed_list, start, goal)
        while current_node != start:
            extracted_plan.append(current_node)
            try:
                current_node = parent_dict_for_plan[current_node]
            except KeyError:
                # print(f"KeyError: {current_node}, {goal}, {start}, {parent_dict_for_plan}")
                errors.append(f"[TRACE ERROR: plan_extraction_error] Plan extraction error at {current_node}")
                break
        extracted_plan.append(start)
        extracted_plan.reverse()
        if DEBUG:
            print("Plan: ", extracted_plan)


    if not plan_syntax_error:
        llm_plan_is_valid, llm_plan_errors_new  = evaluate_plan(start, goal, walls, llm_plan, maze_size)
        llm_plan_errors.extend(llm_plan_errors_new)
        # Check if the extracted plan is same as the llm plan
        if len(extracted_plan) != len(llm_plan):
            errors.append("[TRACE ERROR: plan_length_mismatch] Plan length mismatch")
        else:
            # for i, op in enumerate(llm_plan):
            #     if op['coordinates'] != extracted_plan[i]:

            #         #Pretty print maze with the path
            #         maze_with_path = deepcopy(maze)
            #         table = PrettyTable()
            #         table.field_names = ["X"] + [i for i in range(maze_size[0])]
            #         for i, m in enumerate(maze_with_path):
            #             table.add_row([i] + m)
            #         print(table)
            #         print([j['coordinates'] for j in llm_plan], extracted_plan, parent_dict_for_plan)
            #         errors.append(f"[TRACE ERROR: plan_order_mismatch] Plan order mismatch at step {i}: expected {extracted_plan[i]}, got {op['coordinates']}")
            ## Execute both plans in the maze and check if they reach the goal
            extracted_plan = [{"coordinates": (x, y), "action": "plan"} for x, y in extracted_plan]
            extracted_plan_is_valid, extracted_plan_errors = evaluate_plan(start, goal, walls, extracted_plan, maze_size)
            if not extracted_plan_is_valid:
                errors.append("[TRACE ERROR: extracted_plan_invalid] Extracted plan is invalid")
    if len(errors) == 0:
        trace_is_valid = True
    else:
        trace_is_valid = False
    if len(llm_plan_errors) == 0:
        llm_plan_is_valid = True
    else:
        llm_plan_is_valid = False
    # if plan_syntax_error and not operation_syntax_error:
    #     if not trace_is_valid and not llm_plan_is_valid:
    #         print(errors)
    return trace_is_valid, llm_plan_is_valid, errors, llm_plan_errors

def evaluate_plan(start, goal, walls, plan, maze_size=(10, 10)):
    """
    Evaluate the plan by simulating it in the maze.
    Returns (is_valid, list_of_errors)
    """
    maze = [[0 for _ in range(maze_size[0])] for _ in range(maze_size[1])]
    errors = []
    for wall in walls:
        maze[wall[0]][wall[1]] = 1
    maze[start[0]][start[1]] = 2
    try:
        current_node_plan = plan[0]['coordinates']
    except IndexError:
        print(f"IndexError: {plan}")
        raise IndexError(f"IndexError: {plan}")
    if current_node_plan != start:
        errors.append("[PLAN ERROR: illegal_start] Plan does not start at start node")
        return False, errors

    for i, op in enumerate(plan[1:]):
        previous_node_plan = current_node_plan
        current_node_plan = op['coordinates']
        neighbors = get_neighbors(previous_node_plan, walls)
        if current_node_plan not in neighbors:
            errors.append(f"[PLAN ERROR: illegal_move] Illegal move at step {i}: expected one of {neighbors}, got {current_node_plan}")
            return False, errors
    if current_node_plan != goal:
        errors.append("[PLAN ERROR: goal_not_reached] Plan does not reach goal node")
        return False, errors
    return True, []


def eval_file(file_path, maze_size):
    with open(file_path, "r") as f:
        data = json.load(f)
    trace_is_valid_count = 0
    llm_plan_is_valid_count = 0
    correct_plan = {
        "trace_is_valid": 0,
        "trace_is_invalid": {
            'total': 0
        },
    }
    incorrect_plan = {
        "trace_is_valid": 0,
        "trace_is_invalid": {
            'total': 0
        },
    }
    total_instances = len(data)
    total_rollouts = 0
    for instance in tqdm(data, desc="Evaluating instances", total=len(data)):
        prompt = instance["prompt"]
        for rollout in tqdm(instance["rollouts"], desc="Evaluating rollouts", total=len(instance["rollouts"]), leave=False):
            response = rollout
            trace_is_valid, llm_plan_is_valid, errors, llm_plan_errors = evaluate_trace_response(response, prompt, (maze_size, maze_size))
            if trace_is_valid:
                trace_is_valid_count += 1
            if llm_plan_is_valid:
                llm_plan_is_valid_count += 1
            first_trace_error = errors[0] if errors else None
            first_llm_plan_error = llm_plan_errors[0] if llm_plan_errors else None
            if first_trace_error:
                first_trace_error = first_trace_error.split("]")[0].split(":")[1].strip()
            if first_llm_plan_error:
                first_llm_plan_error = first_llm_plan_error.split("]")[0].split(":")[1].strip()
            if llm_plan_is_valid:
                if trace_is_valid:
                    correct_plan["trace_is_valid"] += 1
                else:
                    if first_trace_error in correct_plan["trace_is_invalid"]:
                        correct_plan["trace_is_invalid"][first_trace_error] += 1
                    else:
                        correct_plan["trace_is_invalid"][first_trace_error] = 1
                    correct_plan["trace_is_invalid"]["total"] += 1

            else:
                if trace_is_valid:
                    incorrect_plan["trace_is_valid"] += 1
                else:
                    if first_trace_error in incorrect_plan["trace_is_invalid"]:
                        incorrect_plan["trace_is_invalid"][first_trace_error] += 1
                    else:
                        incorrect_plan["trace_is_invalid"][first_trace_error] = 1
                    incorrect_plan["trace_is_invalid"]["total"] += 1
                if first_llm_plan_error:
                    if first_llm_plan_error in incorrect_plan:
                        incorrect_plan[first_llm_plan_error] += 1
                    else:
                        incorrect_plan[first_llm_plan_error] = 1
    total_json = {
        "correct_plan": correct_plan,
        "incorrect_plan": incorrect_plan,
    }

    # Get confusion matrix
    confusion_matrix = {
        "correct_plan": {
            "trace_is_valid": total_json["correct_plan"]["trace_is_valid"],
            "trace_is_invalid": total_json["correct_plan"]["trace_is_invalid"]["total"],
        },
        "incorrect_plan": {
            "trace_is_valid": total_json["incorrect_plan"]["trace_is_valid"],
            "trace_is_invalid": total_json["incorrect_plan"]["trace_is_invalid"]["total"],
        },
    }
    #Make a heatmap of the confusion matrix
    print(confusion_matrix)

if __name__ == "__main__":
    prompt= ['start', '1', '0', 'goal', '7', '3', 'wall', '7', '0', 'wall', '0', '1', 'wall', '2', '1', 'wall', '3', '1', 'wall', '8', '1', 'wall', '6', '2', 'wall', '0', '3', 'wall', '3', '3', 'wall', '4', '3', 'wall', '6', '3', 'wall', '0', '4', 'wall', '1', '4', 'wall', '2', '4', 'wall', '5', '4', 'wall', '0', '5', 'wall', '5', '5', 'wall', '8', '5', 'wall', '5', '6', 'wall', '6', '6', 'wall', '1', '7', 'wall', '2', '7', 'wall', '5', '7', 'wall', '7', '7', 'wall', '8', '7', 'wall', '4', '8', 'wall', '6', '8', 'wall', '7', '8', 'wall', '8', '8', 'wall', '0', '9', 'wall', '2', '9', 'wall', '4', '9', 'wall', '5', '9']
    prompt="start 19 13 goal 19 15 wall 0 0 wall 1 0 wall 2 0 wall 3 0 wall 4 0 wall 5 0 wall 6 0 wall 7 0 wall 8 0 wall 9 0 wall 10 0 wall 11 0 wall 12 0 wall 13 0 wall 14 0 wall 15 0 wall 16 0 wall 17 0 wall 18 0 wall 19 0 wall 20 0 wall 21 0 wall 22 0 wall 23 0 wall 24 0 wall 25 0 wall 26 0 wall 27 0 wall 28 0 wall 29 0 wall 0 1 wall 4 1 wall 6 1 wall 8 1 wall 10 1 wall 14 1 wall 24 1 wall 26 1 wall 0 2 wall 2 2 wall 3 2 wall 4 2 wall 6 2 wall 8 2 wall 10 2 wall 11 2 wall 12 2 wall 14 2 wall 15 2 wall 16 2 wall 18 2 wall 19 2 wall 20 2 wall 21 2 wall 22 2 wall 24 2 wall 26 2 wall 28 2 wall 29 2 wall 0 3 wall 8 3 wall 10 3 wall 16 3 wall 18 3 wall 22 3 wall 26 3 wall 28 3 wall 0 4 wall 1 4 wall 2 4 wall 4 4 wall 5 4 wall 6 4 wall 8 4 wall 10 4 wall 12 4 wall 13 4 wall 14 4 wall 16 4 wall 18 4 wall 20 4 wall 22 4 wall 23 4 wall 24 4 wall 25 4 wall 26 4 wall 28 4 wall 0 5 wall 4 5 wall 14 5 wall 20 5 wall 22 5 wall 26 5 wall 0 6 wall 2 6 wall 4 6 wall 6 6 wall 7 6 wall 8 6 wall 10 6 wall 11 6 wall 12 6 wall 14 6 wall 15 6 wall 16 6 wall 17 6 wall 18 6 wall 20 6 wall 21 6 wall 22 6 wall 24 6 wall 25 6 wall 26 6 wall 28 6 wall 0 7 wall 2 7 wall 4 7 wall 8 7 wall 10 7 wall 14 7 wall 16 7 wall 22 7 wall 26 7 wall 28 7 wall 0 8 wall 2 8 wall 4 8 wall 5 8 wall 6 8 wall 7 8 wall 8 8 wall 9 8 wall 10 8 wall 11 8 wall 12 8 wall 13 8 wall 14 8 wall 16 8 wall 17 8 wall 18 8 wall 19 8 wall 20 8 wall 22 8 wall 23 8 wall 24 8 wall 26 8 wall 27 8 wall 28 8 wall 0 9 wall 2 9 wall 8 9 wall 16 9 wall 20 9 wall 24 9 wall 0 10 wall 2 10 wall 4 10 wall 5 10 wall 6 10 wall 7 10 wall 8 10 wall 9 10 wall 10 10 wall 12 10 wall 14 10 wall 16 10 wall 17 10 wall 18 10 wall 20 10 wall 21 10 wall 22 10 wall 24 10 wall 25 10 wall 26 10 wall 28 10 wall 0 11 wall 2 11 wall 8 11 wall 12 11 wall 14 11 wall 16 11 wall 20 11 wall 22 11 wall 26 11 wall 28 11 wall 0 12 wall 1 12 wall 2 12 wall 3 12 wall 4 12 wall 5 12 wall 6 12 wall 7 12 wall 8 12 wall 10 12 wall 12 12 wall 13 12 wall 14 12 wall 16 12 wall 18 12 wall 19 12 wall 20 12 wall 22 12 wall 24 12 wall 26 12 wall 28 12 wall 29 12 wall 0 13 wall 6 13 wall 10 13 wall 12 13 wall 14 13 wall 20 13 wall 22 13 wall 24 13 wall 28 13 wall 0 14 wall 1 14 wall 2 14 wall 3 14 wall 4 14 wall 6 14 wall 8 14 wall 9 14 wall 10 14 wall 12 14 wall 14 14 wall 16 14 wall 17 14 wall 18 14 wall 19 14 wall 20 14 wall 22 14 wall 24 14 wall 26 14 wall 27 14 wall 28 14 wall 0 15 wall 2 15 wall 4 15 wall 8 15 wall 12 15 wall 14 15 wall 20 15 wall 22 15 wall 24 15 wall 28 15 wall 0 16 wall 2 16 wall 4 16 wall 5 16 wall 6 16 wall 7 16 wall 8 16 wall 10 16 wall 12 16 wall 14 16 wall 15 16 wall 16 16 wall 18 16 wall 20 16 wall 22 16 wall 24 16 wall 25 16 wall 26 16 wall 27 16 wall 28 16 wall 0 17 wall 2 17 wall 10 17 wall 14 17 wall 18 17 wall 28 17 wall 0 18 wall 2 18 wall 4 18 wall 6 18 wall 7 18 wall 8 18 wall 10 18 wall 11 18 wall 12 18 wall 13 18 wall 14 18 wall 15 18 wall 16 18 wall 17 18 wall 18 18 wall 20 18 wall 21 18 wall 22 18 wall 23 18 wall 24 18 wall 25 18 wall 26 18 wall 28 18 wall 0 19 wall 2 19 wall 4 19 wall 6 19 wall 8 19 wall 14 19 wall 16 19 wall 22 19 wall 26 19 wall 0 20 wall 2 20 wall 3 20 wall 4 20 wall 6 20 wall 8 20 wall 9 20 wall 10 20 wall 12 20 wall 13 20 wall 14 20 wall 16 20 wall 17 20 wall 18 20 wall 20 20 wall 22 20 wall 24 20 wall 25 20 wall 26 20 wall 27 20 wall 28 20 wall 0 21 wall 2 21 wall 6 21 wall 12 21 wall 16 21 wall 18 21 wall 20 21 wall 22 21 wall 24 21 wall 28 21 wall 0 22 wall 2 22 wall 3 22 wall 4 22 wall 6 22 wall 8 22 wall 10 22 wall 12 22 wall 13 22 wall 14 22 wall 16 22 wall 18 22 wall 20 22 wall 21 22 wall 22 22 wall 24 22 wall 26 22 wall 27 22 wall 28 22 wall 0 23 wall 4 23 wall 6 23 wall 8 23 wall 10 23 wall 18 23 wall 20 23 wall 22 23 wall 26 23 wall 0 24 wall 2 24 wall 4 24 wall 5 24 wall 6 24 wall 8 24 wall 10 24 wall 11 24 wall 12 24 wall 13 24 wall 14 24 wall 15 24 wall 16 24 wall 17 24 wall 18 24 wall 19 24 wall 20 24 wall 22 24 wall 24 24 wall 25 24 wall 26 24 wall 27 24 wall 28 24 wall 0 25 wall 2 25 wall 6 25 wall 8 25 wall 12 25 wall 14 25 wall 18 25 wall 22 25 wall 24 25 wall 28 25 wall 0 26 wall 1 26 wall 2 26 wall 4 26 wall 6 26 wall 8 26 wall 9 26 wall 10 26 wall 11 26 wall 12 26 wall 14 26 wall 16 26 wall 18 26 wall 20 26 wall 21 26 wall 22 26 wall 24 26 wall 25 26 wall 26 26 wall 28 26 wall 0 27 wall 4 27 wall 6 27 wall 16 27 wall 22 27 wall 26 27 wall 0 28 wall 1 28 wall 2 28 wall 3 28 wall 4 28 wall 6 28 wall 7 28 wall 8 28 wall 10 28 wall 11 28 wall 12 28 wall 14 28 wall 16 28 wall 18 28 wall 20 28 wall 21 28 wall 22 28 wall 24 28 wall 25 28 wall 26 28 wall 28 28 wall 29 28 wall 0 29 wall 10 29 wall 14 29 wall 16 29 wall 18 29 wall 22 29"
    prompt=prompt.split(" ")
    # response=['create', '1', '0', 'c0', 'c9', 'close', '1', '0', 'c0', 'c9', 'create', '2', '0', 'c1', 'c8', 'create', '0', '0', 'c1', 'c10', 'create', '1', '1', 'c1', 'c8', 'close', '2', '0', 'c1', 'c8', 'create', '3', '0', 'c2', 'c7', 'close', '1', '1', 'c1', 'c8', 'create', '1', '2', 'c2', 'c7', 'close', '1', '2', 'c2', 'c7', 'create', '1', '3', 'c3', 'c6', 'create', '2', '2', 'c3', 'c6', 'create', '0', '2', 'c3', 'c8', 'close', '2', '2', 'c3', 'c6', 'create', '2', '3', 'c4', 'c5', 'create', '3', '2', 'c4', 'c5', 'close', '3', '2', 'c4', 'c5', 'create', '4', '2', 'c5', 'c4', 'close', '4', '2', 'c5', 'c4', 'create', '5', '2', 'c6', 'c3', 'create', '4', '1', 'c6', 'c5', 'close', '3', '0', 'c2', 'c7', 'create', '4', '0', 'c3', 'c6', 'close', '5', '2', 'c6', 'c3', 'create', '5', '3', 'c7', 'c2', 'create', '5', '1', 'c7', 'c4', 'close', '2', '3', 'c4', 'c5', 'close', '1', '3', 'c3', 'c6', 'close', '5', '3', 'c7', 'c2', 'close', '4', '0', 'c3', 'c6', 'create', '5', '0', 'c4', 'c5', 'create', '4', '1', 'c4', 'c5', 'close', '5', '0', 'c4', 'c5', 'create', '6', '0', 'c5', 'c4', 'create', '5', '1', 'c5', 'c4', 'close', '4', '1', 'c4', 'c5', 'create', '5', '1', 'c5', 'c4', 'close', '5', '1', 'c5', 'c4', 'create', '6', '1', 'c6', 'c3', 'close', '6', '0', 'c5', 'c4', 'close', '6', '1', 'c6', 'c3', 'create', '7', '1', 'c7', 'c2', 'close', '5', '1', 'c5', 'c4', 'close', '7', '1', 'c7', 'c2', 'create', '7', '2', 'c8', 'c1', 'close', '7', '2', 'c8', 'c1', 'create', '8', '2', 'c9', 'c2', 'create', '7', '3', 'c9', 'c0', 'close', '7', '3', 'c9', 'c0', 'plan', '1', '0', 'plan', '2', '0', 'plan', '3', '0', 'plan', '4', '0', 'plan', '4', '1', 'plan', '5', '1', 'plan', '6', '1', 'plan', '7', '1', 'plan', '7', '2', 'plan', '7', '3']
    response= "plan 19 13 plan 19 14 plan 19 15 end"
    response = response.split(" ")
    trace_is_valid, llm_plan_is_valid, errors, llm_plan_errors = evaluate_trace_response(response, prompt, (30, 30))
    print(f"Trace is valid: {trace_is_valid}, LLM plan is valid: {llm_plan_is_valid}")
    print(f"Errors: {errors}")
    print(f"LLM plan errors: {llm_plan_errors}")

