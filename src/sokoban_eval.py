import heapq
from copy import deepcopy
from tqdm import tqdm
import json

DEBUG = False

def parse_response_sokoban(response, DEBUG = False):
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
            action = ' '.join(response[i:i+12])
            if  "close" in action or "eos" in action or "plan" in action:
                extra_action = [j for j in response[i:i+12] if "close" in j or "eos" in j or "plan" in j][0]
                if DEBUG:   
                    print(f"[-] Syntax error: {action}")
                operation_syntax_error = True
                i=i+action.split(" ").index(extra_action)
            else:
                string_response.append(action)
                try:
                    action = {
                        'action': 'create',
                        'worker': (int(response[i+2]), int(response[i+3])),
                        'boxes': [(int(response[i+5]), int(response[i+6])), (int(response[i+8]), int(response[i+9]))],
                        'cost': int(response[i+10][1:]),
                        'heuristic': int(response[i+11][1:])
                    }
                    operations.append(action)
                except Exception as e:
                    operation_syntax_error = True
                
                i += 12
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
                        'worker': (int(response[i+2]), int(response[i+3])),
                        'boxes': [(int(response[i+5]), int(response[i+6])), (int(response[i+8]), int(response[i+9]))],
                        'cost': int(response[i+10][1:]),
                        'heuristic': int(response[i+11][1:])
                    }
                    operations.append(action)
                except Exception as e:
                    operation_syntax_error = True
                i += 12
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

def load_sokoban_state(prompt):
    """Reads the Sokoban prompt from a text file and initializes the grid."""
    walls, boxes, docks = [], set(), set()
    worker = None

    i = 0
    while i < len(prompt):
        entity, x, y = prompt[i], int(prompt[i+1]), int(prompt[i+2])
        if entity == "worker":
            worker = (x, y)
        elif entity == "box":
            boxes.add((x,y))
        elif entity == "dock":
            docks.add((x, y))
        elif entity == "wall":
            walls.append((x, y))
        i+=3
    return worker, boxes, docks, walls


def is_valid_move(worker, direction, boxes, walls):
    """Checks if a move is valid."""
    new_worker = (worker[0] + direction[0], worker[1] + direction[1])
    #print(f"New worker: {new_worker}")
    if new_worker in walls:  # Hit a wall
        return False
    # if new_worker == (1,1):
    #     print(f"New worker: {new_worker}")
    #    # print(f"Worker: {worker}")
    #     print(f"Direction: {direction}")
    #     print(f"Boxes: {boxes}")
    #     print(f"Walls: {walls}")

    
    if new_worker in boxes:  # Pushing a box
        new_box = (new_worker[0] + direction[0], new_worker[1] + direction[1])
        if new_box in walls or new_box in boxes:  # Box pushed into wall or another box
            return False
    return True


def get_neighbors(worker, boxes, walls,docks):
    """Generates valid successor states with movement direction."""
    neighbors = []
    directions = [(-1, 0), (1, 0), (0, -1), (0, 1)]  # Up, Down, Left, Right

    for dx, dy in directions:
        if is_valid_move(worker, (dx, dy), boxes, walls):
            new_worker = (worker[0] + dx, worker[1] + dy)
            new_boxes = set(boxes)

            if new_worker in boxes:  # If moving into a box, push it
                new_box = (new_worker[0] + dx, new_worker[1] + dy)
                new_boxes.remove(new_worker)
                new_boxes.add(new_box)

            neighbor = {
                "worker":new_worker,
                "boxes":new_boxes
                }
            neighbors.append(neighbor)

    return neighbors

def manhattan_heuristic(boxes, docks):
    """Computes Manhattan distance heuristic for A*."""
    return sum(min(abs(bx - gx) + abs(by - gy) for gx, gy in docks) for bx, by in boxes)


def solve_sokoban(file_path):
    """Runs A* algorithm to find the optimal solution and returns the worker's path."""
    worker, boxes, docks, walls = load_sokoban_state(file_path)
    
    pq = [(manhattan_heuristic(boxes, docks), 0, worker, boxes, [worker])]  # (f, cost, worker, boxes, worker_path)
    visited = set()
    came_from = {}

    while pq:
        _, cost, worker, boxes, worker_path = heapq.heappop(pq)
        state = (worker, boxes)

        if all(box in docks for box in boxes):  # Goal check
            return cost, worker_path  # Return solution cost and worker's path

        if state in visited:
            continue
        visited.add(state)

        for new_worker, new_boxes in get_neighbors(worker, boxes, walls):
            new_state = (new_worker, new_boxes)
            if new_state not in visited:
                came_from[new_state] = (state, new_worker)
                heapq.heappush(pq, (cost + 1 + manhattan_heuristic(new_boxes, docks), cost + 1, new_worker, new_boxes, worker_path + [new_worker]))

    return -1, []  # No solution

def evaluate_trace_response(response, prompt, grid_size=(7, 7)):
    """
    Evaluate the trace response from the model
    """
    worker, boxes, docks, walls = load_sokoban_state(prompt)

    
    response = [x for x in response if x != "solution" and x != "end"]
    
    operations, llm_plan, string_response, operation_syntax_error, plan_syntax_error = parse_response_sokoban(response)
    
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
    open_list = [{"worker": worker, "boxes": list(boxes), "cost": 0, "heuristic": manhattan_heuristic(boxes, docks)}]  # list of (x,y,cost,heuristic)
    closed_list = []
    parent_dict_for_plan = {}
    last_closed = None
    g_score = {}
    
    for op in operations:
        coords = [op["worker"]] + list(op["boxes"])
        #print("COORDS: ", coords)
        op_worker = op["worker"]
        op_boxes = op["boxes"]
        node = {"worker": op_worker, "boxes": op_boxes, "cost": op["cost"], "heuristic": op["heuristic"]}
        if DEBUG:
            print(f"Processing operation: {op}")
            print(f"Open list: {open_list}")
        
        for x, y in coords:
        # Check if coordinates are valid (within 0-9 bounds)
            if not (0 <= x <= grid_size[0] - 1 and 0 <= y <= grid_size[1] - 1):
                errors.append(f"[TRACE ERROR: invalid_coordinates] Invalid coordinates: ({x}, {y})")
                continue
                
            # Check if coordinates are walls
            if coords in walls:
                errors.append(f"[TRACE ERROR: create_close_wall] Attempted to create/close wall at ({x}, {y})")
                continue
        
        if op["action"] == "create":
            if last_closed: 
                # Get neighbors of last closed node
                neighbors = get_neighbors(last_closed["worker"], last_closed["boxes"], walls, docks)

                if not any(n["worker"] == op_worker and n["boxes"] == set(op_boxes) for n in neighbors):
                    errors.append(f"[TRACE ERROR: create_non_neighbor] Attempted to create node ({op}) that is not a neighbor of the last closed node ({last_closed})")
                    continue
            # Check if node is already in closed list
            if node in closed_list:
                errors.append(f"[TRACE ERROR: create_already_closed] Attempted to create node ({x}, {y}) that is already closed")
                continue

            # if node["worker"] == (2, 1):
            #     print(f"CREATEEEEEE \n")
            #     print(f"Node: {node}")
            #     print(f"Neighbors: {neighbors}")
            #     print(f"boxes: {boxes}")

            existing_entries = [(i, entry) for i, entry in enumerate(open_list) if entry["worker"] == op_worker and entry["boxes"] == op_boxes]
            if existing_entries:
                existing_entry = existing_entries[0]
                if op["cost"] < existing_entry[1]["cost"]:
                    open_list[existing_entry[0]] = node
            else:
                open_list.append(node)

            coords_key = tuple(coords)  # Now hashable


# Use coords_key as the key
            if last_closed is not None:
                if coords_key not in g_score or op["cost"] < g_score[coords_key]:
                    g_score[coords_key] = op["cost"]
                    parent_dict_for_plan[coords_key] = tuple([last_closed["worker"]] + list(last_closed["boxes"]))
            else:
                g_score[coords_key] = op["cost"]
            
        elif op["action"] == "close":
            node_in_open_list = False
            open_list_index = None
            lowest_f_value = grid_size[0] * grid_size[1]
            for i, past_node in enumerate(open_list):
                node_worker = past_node["worker"]
                node_boxes = past_node["boxes"]
                node_cost = past_node["cost"]
                node_heuristic = past_node["heuristic"]

                f_value = node_cost + node_heuristic
                if f_value < lowest_f_value:
                    lowest_f_value = f_value
                #print("LOWEST F VALUE: ", lowest_f_value)
                if node_worker == op_worker and set(node_boxes) == set(op_boxes) and node_cost == op["cost"] and node_heuristic == op["heuristic"]:
                    #for box in node_boxes:
                    
                    node_in_open_list = True
                    open_list_index = i
                    #print("FOUNDDDD")
                    
            if not node_in_open_list:
                print(open_list)
                errors.append(f"[TRACE ERROR: close_not_in_open_list] Attempted to close node ({op}) that is not in open list")
                continue

            if op["cost"] + op["heuristic"] != lowest_f_value:
                errors.append(f"[TRACE ERROR: close_not_lowest_f_value] Attempted to close node ({op}) that is not the lowest f value in open list, f value is {op['cost'] + op['heuristic']} and lowest f value is {lowest_f_value} for node {past_node}")
                continue

            open_list.pop(open_list_index)
            closed_list.append(node)
            last_closed = deepcopy(node)

            
    extracted_plan = []
    goal_reached = False

    for node in closed_list:
        node_boxes = node["boxes"]
        if len(node_boxes) == len(docks) and all(node_boxes.count(dock) == 1 for dock in docks):
            # Each dock appears exactly once in boxes, and lengths match
            # Do something:
            goal_reached = True
            goal_worker = node["worker"]
            node_key = tuple([node["worker"]] + list(node["boxes"]))

            if DEBUG:
                print(parent_dict_for_plan, closed_list, worker, goal_worker)
            
            while parent_dict_for_plan.get(node_key) != None:
                extracted_plan.append(goal_worker)
                try:
                    goal_worker_key = parent_dict_for_plan[node_key]
                    goal_worker = goal_worker_key[0]
                    node_key = goal_worker_key
                    #print("GOAL WORKER: ", goal_worker)
                except KeyError:
                    errors.append(f"[TRACE ERROR: plan_extraction_error] Plan extraction error at {goal_worker}")
                    break
            extracted_plan.append(worker)
            extracted_plan.reverse()
            if DEBUG:
                print("Plan: ", extracted_plan)
            break
    
    if not goal_reached:
        errors.append("[TRACE ERROR: goal_not_reached] Goal was not reached")
    
  
    if len(errors) == 0:
        trace_is_valid = True
    else:
        trace_is_valid = False
    
    if not plan_syntax_error:
        #print(f"LLM PLAN: {llm_plan}")
        #print( "Extracted plan: ", extracted_plan)
        llm_plan_is_valid, llm_plan_errors_new  = plan_validator(boxes, docks, walls, worker, llm_plan)
        #print("LLM PLAN EVAL")
        #print(llm_plan_errors_new)
        llm_plan_errors.extend(llm_plan_errors_new)

        if len(extracted_plan) != len(llm_plan):
            errors.append("[TRACE ERROR: plan_length_mismatch] Plan length mismatch")
        else:
            extracted_plan = [{"coordinates": (x, y), "action": "plan"} for x, y in extracted_plan]
            extracted_plan_is_valid, extracted_plan_errors = plan_validator(boxes, docks, walls, worker, extracted_plan)
            #print(extracted_plan_errors)
            if not extracted_plan_is_valid:
                errors.append("[TRACE ERROR: extracted_plan_invalid] Extracted plan is invalid")
    
    if len(errors) == 0:
        trace_is_valid = True
    else:
        trace_is_valid = False
    
    if llm_plan_errors == []:
        llm_plan_is_valid = True
    else:
        llm_plan_is_valid = False
    
    return trace_is_valid, llm_plan_is_valid, errors, llm_plan_errors

                
                




def plan_validator(boxes, docks, walls, start, plan):
    errors = []
    curr_boxes = boxes  

    try:
        current_node_plan = plan[0]['coordinates']
    except IndexError:
        print(f"IndexError: {plan}")
        raise IndexError(f"IndexError: {plan}")
    if current_node_plan != start:
        errors.append("[PLAN ERROR: illegal_start] Plan does not start at start node")
        return False, errors

    # Validate each move in the plan
    for i, op in enumerate(plan[1:]):
        
        previous_node_plan = current_node_plan
        current_node_plan = op['coordinates']
        neighbors = get_neighbors(previous_node_plan, curr_boxes, walls, docks)
        if current_node_plan not in [neighbor['worker'] for neighbor in neighbors]:
            print(f"Previous node step : {previous_node_plan}")
            errors.append(f"[PLAN ERROR: illegal_move] Illegal move at step {i}: expected one of valid neighbors {neighbors}, got {current_node_plan}")
            return False, errors
        else:
            curr_boxes = [neighbor['boxes'] for neighbor in neighbors if neighbor['worker'] == current_node_plan][0]
            
            #print(curr_boxes)
        
    if not curr_boxes.issubset(docks):
        print(f"curr_boxes: {curr_boxes}, docks: {docks}")
        errors.append("[PLAN ERROR: goal_not_reached] Not all boxes are at dock positions")
        return False, errors

    return True, []


def eval_file(file_path, grid_size):
    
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
    with open(file_path, "r") as f:
        data = f.readlines()
    # tqdm adds a progress bar showing completion status, estimated time remaining,
    # and processing speed for the loop over data. The desc parameter sets the
    # description text and total specifies the total number of iterations.
    for instance in tqdm(data, desc="Evaluating instances", total=len(data)):
        entry = json.loads(instance)
        data_pt = entry["text"]
        match = re.search(r'reasoning\s+(.*)', data_pt)
        if match:
            prompt = data_pt[:match.start()].split()[1:]
            #print(prompt)
            reasoning_text = match.group(1).split()
           # print(reasoning_text)
        else:
            print("No 'reasoning' found in text.")
        #prompt = instance["prompt"]
        
        #print(prompt)
        #print(reasoning_text)
        trace_is_valid, llm_plan_is_valid, errors, llm_plan_errors = evaluate_trace_response(reasoning_text, prompt, grid_size)
        #print(errors)
        #print(llm_plan_errors)
        #break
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
    import json
    import re

    # with open("sokoban_data/test_sokoban_data_4k_seq_len_183_dpts_no_reasoning_words.jsonl", "r") as f:
    #     for line in f:
    #         entry = json.loads(line)
    #         data_pt = entry["text"]
    #         match = re.search(r'reasoning\s+(.*)', data_pt)
    #         if match:
    #             prompt = data_pt[:match.start()]
    #             print(prompt)
    #             reasoning_text = match.group(1)

    #             print(reasoning_text)
    #         else:
    #             print("No 'reasoning' found in text.")
    #         break

    eval_file("sokoban_data/train_sokoban_data_4k_seq_len_8930_dpts_no_reasoning_words.jsonl", (7, 7))