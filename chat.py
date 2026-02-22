while True:
    prompt = input("\nYou: ")
    if prompt.lower() in ['quit', 'exit']:
        break
    print("Model:", end=" ")
    # call the generate function with prompt...
    